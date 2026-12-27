package witdraw
package marginal

import dimwit.*
import dimwit.random.Random
import dimwit.stats.*
import witdraw.repeat.{ItemContext, Plate}
import witdraw.inference.Latent

class MarginalizeSuite extends munit.FunSuite:

  override def beforeAll(): Unit = dimwit.initialize()

  override val munitTimeout = scala.concurrent.duration.Duration(300, "s")

  trait N derives Label

  lazy val xs = Tensor1(Axis[N]).fromArray(Array(0.3f, -1.2f, 2.5f, 1.9f))

  object Mu extends Site[Tensor0[Float32]]
  object Z extends Site[Tensor0[Int32]]
  object B extends Site[Tensor0[Bool]]
  object X extends Site[Tensor1[N, Float32]]

  def normal(loc: Tensor0[Float32]) =
    Normal(Tensor.like(xs).fill(0f) +! loc, Tensor.like(xs).fill(1f))

  /** A change of the mean by `z`, uniform over 0 to 2. */
  def model(using ProbContext) =
    val mu = Mu ~ Normal(0f, 1f)
    val z = Z ~ DiscreteUniform(0, 3)
    val x = X ~ normal(mu + z.asFloat32)
    (mu = mu, z = z, x = x)

  def posterior(using ProbContext) = observe(X := xs)(model)

  lazy val latent = Latent.discover(marginalize(Z)(posterior))
  lazy val withZ = latent.resultOf(sampleLast(Z)(posterior))

  def logSumExp(ls: Seq[Double]): Double =
    val m = ls.max
    m + math.log(ls.map(l => math.exp(l - m)).sum)

  def logLik(loc: Float): Double = normal(Tensor0(loc)).logProb(xs).asFloat.item.toDouble

  /** `log p(mu, x)`, with `z` summed out by hand. */
  def byHand(mu: Float): Double =
    val logPrior = Normal(Tensor0(0f), Tensor0(1f)).logProb(Tensor0(mu)).asFloat.item
    logPrior + logSumExp((0 to 2).map(z => math.log(1.0 / 3) + logLik(mu + z)))

  def posteriorByHand(mu: Float): Seq[Double] =
    val joint = (0 to 2).map(z => logLik(mu + z))
    joint.map(l => math.exp(l - logSumExp(joint)))

  test("the sites summed out are not parameters"):
    assertEquals(latent.sites.map(_.name), Seq("Mu"))

  test("the log-density is the one with the site summed out by hand"):
    // observed outside the block, as in latent, and inside it
    val inside = Latent.discover(marginalize(Z)(observe(X := xs)(model)))
    val outside = Latent.discover(observe(X := xs)(marginalize(Z)(model)))
    for l <- Seq(inside, outside); mu <- Seq(-1f, 0.4f, 2f) do
      val p = l.initWith(Mu := Tensor0(mu))
      // Mu is unconstrained: no Jacobian
      assertEqualsDouble(l.logDensity(p).item.toDouble, byHand(mu), 1e-3)
      assertEqualsDouble(l.modelLogDensity(p).item.toDouble, byHand(mu), 1e-3)

  test("sampleLast draws the site from its posterior given the parameters"):
    val n = 400
    val p = latent.initWith(Mu := Tensor0(0.4f))
    val zs = Random.Key(7).split(n).map(k => withZ.result(p, k).z.item)
    val counts = zs.groupMapReduce(identity)(_ => 1)(_ + _)
    posteriorByHand(0.4f).zipWithIndex.foreach: (prob, z) =>
      assertEqualsDouble(counts.getOrElse(z, 0).toDouble / n, prob, 0.07, s"z = $z")

  test("sampleLast keeps the joint distribution"):
    for z <- 0 to 2 do
      val at = Seq(Mu := Tensor0(0.4f), X := xs, Z := Tensor0(z))
      assertEqualsFloat(
        ModelScorer.run(observe(at*)(sampleLast(Z)(model))).item,
        ModelScorer.run(observe(at*)(model)).item,
        1e-4f
      )
    // a value that z cannot have
    val impossible = ModelScorer.run(observe(Mu := Tensor0(0.4f), X := xs, Z := Tensor0(3))(sampleLast(Z)(model)))
    assertEquals(impossible.item, Float.NegativeInfinity)

  test("samplesOf draws the site with a key of its own for each draw"):
    // a chain that stays at one position: its draws of z follow the posterior there
    val n = 400
    val p = latent.initWith(Mu := Tensor0(0.4f))
    val chain = inference.Chain(Seq.fill(n)(p -> ()), Random.Key(8))
    val samples = chain.samplesOf(Random.Key(9), sampleLast(Z)(posterior))
    val counts = samples.map(_.z.item).groupMapReduce(identity)(_ => 1)(_ + _)
    posteriorByHand(0.4f).zipWithIndex.foreach: (prob, z) =>
      assertEqualsDouble(counts.getOrElse(z, 0).toDouble / n, prob, 0.07, s"z = $z")
    // the parameters are those of the draws, and the data are the data
    assertEqualsFloat(samples.head.mu.item, 0.4f, 1e-5f)
    assertEquals(samples.head.x.toArray.toSeq, xs.toArray.toSeq)

  test("samplesOf the model without its observations draws new data"):
    val p = latent.initWith(Mu := Tensor0(30f))
    val chain = inference.Chain(Seq.fill(20)(p -> ()), Random.Key(8))
    val samples = chain.samplesOf(Random.Key(9), model)
    assert(samples.forall(s => math.abs(s.x.mean.item - 31f) < 4f))
    assertEquals(samples.map(_.x.toArray.toSeq).distinct.size, 20)

  test("a program that would ignore an observation, or lacks a latent site, is an error"):
    val ignores = intercept[IllegalArgumentException](latent.resultOf(posterior))
    assert(ignores.getMessage.contains("'Z' would be drawn without regard to 'X'"), ignores.getMessage)
    val lacks = intercept[IllegalArgumentException](latent.resultOf(Z ~ DiscreteUniform(0, 3)))
    assert(lacks.getMessage.contains("never samples it"), lacks.getMessage)

  test("several sites are summed out over all combinations of their values"):
    def twoSites(using ProbContext) =
      val z = Z ~ DiscreteUniform(0, 3)
      val b = B ~ Bernoulli(Prob(Tensor0(0.3f)))
      val mu = Mu ~ Normal(0f, 1f)
      X ~ normal(mu + z.asFloat32 + where(b, Tensor0(5f), Tensor0(0f)))
      (z = z, b = b)
    val both = Latent.discover(marginalize(Z, B)(observe(X := xs)(twoSites)))
    assertEquals(both.sites.map(_.name), Seq("Mu"))
    val p = both.initWith(Mu := Tensor0(0.2f))
    val terms =
      for z <- 0 to 2; (b, pb) <- Seq((0f, 0.7), (5f, 0.3))
      yield math.log(pb / 3) + logLik(0.2f + z + b)
    val logPrior = Normal(Tensor0(0f), Tensor0(1f)).logProb(Tensor0(0.2f)).asFloat.item
    // compiled as a whole, which is quicker than operation by operation
    assertEqualsDouble(jit(both.modelLogDensity)(p).item.toDouble, logPrior + logSumExp(terms), 1e-3)
    // and sampled last, one after the other, they keep the joint distribution
    val at = Seq(Mu := Tensor0(0.2f), X := xs, Z := Tensor0(1), B := Tensor0(true))
    assertEqualsFloat(
      ModelScorer.run(observe(at*)(sampleLast(Z, B)(twoSites))).item,
      ModelScorer.run(observe(at*)(twoSites)).item,
      1e-4f
    )

  test("a forward run draws from the model: the site summed out, then the others given it"):
    // compiled once: otherwise every run dispatches each operation on its own
    val run = jit((k: Random.Key) => ForwardSampler.run(k)(sampleLast(Z)(model)))
    val runs = (0 until 150).map(i => run(Random.Key(i)))
    val counts = runs.groupMapReduce(_.z.item)(_ => 1)(_ + _)
    for z <- 0 to 2 do assertEqualsDouble(counts.getOrElse(z, 0) / 150.0, 1.0 / 3, 0.12, s"z = $z")
    // x is centred on mu + z, so z is close to the mean of x - mu
    val err = runs.map(r => math.abs((r.x.mean - r.mu).item - r.z.item)).sum / runs.size
    assert(err < 0.6, s"mean distance of z from mean(x) - mu: $err")

  test("summing out an observed site is an error"):
    val error = intercept[IllegalArgumentException]:
      Latent.discover(marginalize(Z)(observe(X := xs, Z := Tensor0(1))(model)))
    assert(error.getMessage.contains("its value is fixed in the program"), error.getMessage)

  test("a site summed out is no longer in the program, so observing it is an error"):
    val error = intercept[IllegalArgumentException]:
      Latent.discover(observe(Z := Tensor0(1))(marginalize(Z)(posterior)))
    assert(error.getMessage.contains("never samples it"), error.getMessage)

  test("summing out a site whose values cannot be listed is an error"):
    object Count extends Site[Tensor0[Int32]]
    val error = intercept[IllegalArgumentException]:
      Latent.discover(marginalize(Count)(Count ~ Poisson(Tensor0(2f))))
    assert(error.getMessage.contains("cannot be listed"), error.getMessage)

  test("summing out a site whose values depend on other sites is an error"):
    object Upper extends Site[Tensor0[Int32]]
    def dependent(using ProbContext) =
      val upper = Upper ~ DiscreteUniform(2, 1000)
      Z ~ DiscreteUniform(Tensor0(0), upper)
    val error = intercept[Exception]:
      Latent.discover(marginalize(Upper, Z)(dependent))
    assert(error.getMessage.contains("depend on other sites"), error.getMessage)

  test("values that depend on a latent site are an error also under jit, where every value is traced"):
    object Scale extends Site[Tensor0[Float32]]
    def scaled(using ProbContext) =
      val scale = Scale ~ HalfNormal(0f, 1f)
      val z = Z ~ DiscreteUniform(Tensor0(0), where(scale > Tensor0(1f), Tensor0(4), Tensor0(2)))
      X ~ normal(z.asFloat32)
    // in the traced run of discover, scale is a number
    val latent = Latent.discover(marginalize(Z)(observe(X := xs)(scaled)))
    val error = intercept[Exception](jit(latent.logDensity)(latent.init))
    assert(error.getMessage.contains("depend on other sites"), error.getMessage)

  test("summing out a site that is not scalar, outside plates, is an error"):
    object Zs extends Site[Tensor1[N, Int32]]
    val (lo, hi) = (Tensor1(Axis[N] -> 4).fill(0), Tensor1(Axis[N] -> 4).fill(3))
    val error = intercept[IllegalArgumentException]:
      Latent.discover(marginalize(Zs)(Zs ~ DiscreteUniform(lo, hi)))
    assert(error.getMessage.contains("declare the site in a plate"), error.getMessage)

  // a mixture of normals, with the label of every point summed out in its item
  trait Data derives Label
  trait Comp derives Label

  lazy val weights = Tensor1(Axis[Comp]).fromArray(Array(0.3f, 0.3f, 0.4f))
  lazy val yData = Tensor1(Axis[Data]).fromArray(Array(-4.8f, -5.3f, 0.2f, 0.1f, -0.4f, 5.2f, 4.6f, 5.1f, 4.9f))
  lazy val locsPrior = Normal(Tensor1(Axis[Comp]).fromArray(Array(-5f, 0f, 5f)), Tensor.like(weights).fill(1f))

  object mix extends Model:
    object Locs extends Site[Tensor1[Comp, Float32]]

    object point extends Plate[Data], Model:
      object Z extends Site[Tensor0[Int32]]
      object Y extends Site[Tensor0[Float32]]

      def apply(locs: Tensor1[Comp, Float32])(using ItemContext) =
        val z = Z ~ Categorical(Prob(weights))
        (z = z, y = Y ~ Normal(locs.select(Axis[Comp].at(z)), Tensor0(1f)))

    def apply(n: Int)(using ProbContext) =
      val locs = Locs ~ locsPrior
      val pts = point.repeat(Axis[Data] -> n)(point(locs))
      (locs = locs, z = pts.z, y = pts.y)

  def mixByHand(locs: Array[Float]): Double =
    val prior = locsPrior.logProb(Tensor1(Axis[Comp]).fromArray(locs)).asFloat.item.toDouble
    val w = weights.toArray
    prior + yData.toArray.map { y =>
      logSumExp(w.indices.map(k =>
        math.log(w(k)) + Normal(Tensor0(locs(k)), Tensor0(1f)).logProb(Tensor0(y)).asFloat.item.toDouble
      ))
    }.sum

  def mixObserved(using ProbContext) = observe(mix.point.Y := yData)(mix(yData.shape(Axis[Data])))

  lazy val mixLatent = Latent.discover(marginalize(mix.point.Z)(mixObserved))
  lazy val mixWithZ = mixLatent.resultOf(sampleLast(mix.point.Z)(mixObserved))

  test("in a plate, the site is summed out in every item: the log-density is the mixture by hand"):
    assertEquals(mixLatent.sites.map(_.name), Seq("mix.Locs"))
    for locs <- Seq(Array(-5f, 0f, 5f), Array(-4.5f, 0.5f, 4f)) do
      val p = mixLatent.initWith(mix.Locs := Tensor1(Axis[Comp]).fromArray(locs))
      assertEqualsDouble(mixLatent.logDensity(p).item.toDouble, mixByHand(locs), 1e-3)

  test("in a plate, sampleLast draws each item's value"):
    val p = mixLatent.initWith(mix.Locs := Tensor1(Axis[Comp]).fromArray(Array(-5f, 0f, 5f)))
    // the components are far apart: each point's label is all but certain
    assertEquals(mixWithZ.result(p, Random.Key(0)).z.toArray.toSeq, Seq(0, 0, 1, 1, 1, 2, 2, 2, 2))

  test("in a plate, each item draws the site with a key of its own"):
    // the components are close: each point's label is uncertain, and the
    // labels of the items are drawn independently
    val p = mixLatent.initWith(mix.Locs := Tensor1(Axis[Comp]).fromArray(Array(0f, 0.01f, 0.02f)))
    val zs = Random.Key(9).split(20).flatMap(k => mixWithZ.result(p, k).z.toArray.toSeq)
    val perItem = zs.grouped(9).toSeq.transpose
    // not all items agree in a draw, and each item varies over draws
    assert(zs.grouped(9).exists(_.distinct.size > 1), zs)
    assert(perItem.forall(_.distinct.size > 1), perItem)

  test("in a plate, sampleLast keeps the joint distribution"):
    val at = Seq(
      mix.Locs := Tensor1(Axis[Comp]).fromArray(Array(-4.5f, 0.5f, 4f)),
      mix.point.Z := Tensor1(Axis[Data]).fromArray(Array(0, 0, 1, 1, 2, 2, 2, 1, 2))
    )
    assertEqualsFloat(
      ModelScorer.run(observe(at*)(sampleLast(mix.point.Z)(mixObserved))).item,
      ModelScorer.run(observe(at*)(mixObserved)).item,
      1e-3f
    )

  test("in a plate, a site after the one summed out can be latent, and the log-density is the integral's"):
    // y | x, z with x latent in every item: p(x, y) = sum_z p(z) p(x | z) p(y | x, z)
    object two extends Model:
      object point extends Plate[Data], Model:
        object Z extends Site[Tensor0[Bool]]
        object U extends Site[Tensor0[Float32]]
        object Y extends Site[Tensor0[Float32]]
        def apply()(using ItemContext) =
          val z = Z ~ Bernoulli(Prob(Tensor0(0.3f)))
          val m = where(z, Tensor0(2f), Tensor0(-1f))
          val u = U ~ Normal(m, Tensor0(1f))
          (z = z, u = u, y = Y ~ Normal(u * m, Tensor0(0.5f)))
      def apply(n: Int)(using ProbContext) = point.repeat(Axis[Data] -> n)(point())
    val (us, ys) = (Array(0.3f, -1.2f, 2.1f), Array(0.5f, 1.4f, 3f))
    def v(xs: Array[Float]) = Tensor1(Axis[Data]).fromArray(xs)
    def logNormal(x: Double, m: Double, s: Double) =
      -0.5 * math.pow((x - m) / s, 2) - math.log(s) - 0.5 * math.log(2 * math.Pi)
    val byHand = us.zip(ys).map((u, y) =>
      logSumExp(Seq((0.3, 2.0), (0.7, -1.0)).map((p, m) => math.log(p) + logNormal(u, m, 1) + logNormal(y, u * m, 0.5)))
    ).sum
    val l = Latent.discover(marginalize(two.point.Z)(observe(two.point.Y := v(ys))(two(3))))
    assertEquals(l.sites.map(_.name), Seq("two.point.U"))
    assertEqualsDouble(l.logDensity(l.initWith(two.point.U := v(us))).item.toDouble, byHand, 1e-3)

  test("in a plate, two sites of an item are summed out over all combinations"):
    object pairs extends Model:
      object point extends Plate[Data], Model:
        object A extends Site[Tensor0[Int32]]
        object C extends Site[Tensor0[Int32]]
        object Y extends Site[Tensor0[Float32]]
        def apply()(using ItemContext) =
          val a = A ~ DiscreteUniform(0, 2)
          val c = C ~ DiscreteUniform(Tensor0(1), Tensor0(4))
          (a = a, c = c, y = Y ~ Normal(a.asFloat32 * Tensor0(3f) + c.asFloat32, Tensor0(1f)))
      def apply(n: Int)(using ProbContext) = point.repeat(Axis[Data] -> n)(point())
    import pairs.point
    val ys = Array(0.3f, 4.4f, 6f)
    val y = point.Y := Tensor1(Axis[Data]).fromArray(ys)
    val byHand = ys.map(y =>
      logSumExp(
        for a <- 0 to 1; c <- 1 to 3
        yield -math.log(6) - 0.5 * math.pow(y - 3 * a - c, 2) - 0.5 * math.log(2 * math.Pi)
      )
    ).sum
    assertEqualsDouble(ModelScorer.run(marginalize(point.A, point.C)(observe(y)(pairs(3)))).item.toDouble, byHand, 1e-3)
    val at = Seq(
      point.A := Tensor1(Axis[Data]).fromArray(Array(0, 1, 1)),
      point.C := Tensor1(Axis[Data]).fromArray(Array(3, 1, 2))
    )
    assertEqualsFloat(
      ModelScorer.run(observe(at*)(sampleLast(point.A, point.C)(observe(y)(pairs(3))))).item,
      ModelScorer.run(observe((y +: at)*)(pairs(3))).item,
      1e-4f
    )

  /** Two plates, each with a label per item, and a site after them, of which
    * the first gives its labels away if `leaks`.
    */
  object plates extends Model:
    object W extends Site[Tensor0[Float32]]
    object left extends Plate[Data], Model:
      object Z extends Site[Tensor0[Int32]]
      object Y extends Site[Tensor0[Float32]]
      def apply()(using ItemContext) =
        val z = Z ~ DiscreteUniform(0, 2)
        (z = z, y = Y ~ Normal(z.asFloat32, Tensor0(1f)))
    object right extends Plate[N], Model:
      object Z extends Site[Tensor0[Int32]]
      object Y extends Site[Tensor0[Float32]]
      def apply()(using ItemContext) =
        val z = Z ~ DiscreteUniform(0, 3)
        (z = z, y = Y ~ Normal(z.asFloat32, Tensor0(1f)))
    def apply(leaks: Boolean)(using ProbContext) =
      val l = left.repeat(Axis[Data] -> 2)(left())
      val r = right.repeat(Axis[N] -> 3)(right())
      val w = W ~ Normal(if leaks then l.z.asFloat32.sum else l.y.sum, Tensor0(1f))
      (l = l.z, r = r.z, w = w)

  def platesObserved(leaks: Boolean)(using ProbContext) =
    observe(
      plates.left.Y := Tensor1(Axis[Data]).fromArray(Array(0.2f, 1.1f)),
      plates.right.Y := Tensor1(Axis[N]).fromArray(Array(0.4f, 2.2f, 1f)),
      plates.W := Tensor0(1.5f)
    )(plates(leaks))

  test("sites of several plates are summed out, with sites after them that do not depend on them"):
    def logNormal(x: Double, m: Double) = -0.5 * (x - m) * (x - m) - 0.5 * math.log(2 * math.Pi)
    def item(y: Double, n: Int) = logSumExp((0 until n).map(z => -math.log(n) + logNormal(y, z)))
    val byHand = item(0.2, 2) + item(1.1, 2) + item(0.4, 3) + item(2.2, 3) + item(1, 3) + logNormal(1.5, 1.3)
    val lp = ModelScorer.run(marginalize(plates.left.Z, plates.right.Z)(platesObserved(leaks = false)))
    assertEqualsDouble(lp.item.toDouble, byHand, 1e-3)

  test("in a plate, a site outside that depends on the one summed out is an error"):
    val error = intercept[IllegalArgumentException]:
      ModelScorer.run(marginalize(plates.left.Z, plates.right.Z)(platesObserved(leaks = true)))
    assert(error.getMessage.contains("'plates.W' depends on 'plates.left.Z'"), error.getMessage)

  test("in a plate, NUTS samples the marginal model"):
    val (warmupKey, sampleKey) = Random.Key(5).split2()
    val t0 = System.nanoTime()
    val adapted = inference.NUTS.adapt(mixLatent, warmupKey, mixLatent.init, numSteps = 300)
    val chain = adapted.sample(sampleKey, 300)
    println(f"mixture with labels summed out, NUTS 300 + 300 steps: ${(System.nanoTime() - t0) / 1e9}%.1f s, " +
      s"divergences ${chain.numDivergent}")
    val samples = chain.samplesOf(Random.Key(6), sampleLast(mix.point.Z)(mixObserved))
    val means = samples.map(_.locs.toArray).transpose.map(xs => xs.sum / xs.size)
    means.zip(Array(-5f, 0f, 5f)).foreach((m, t) => assertEqualsFloat(m, t, 0.8f))

  test("a site of a plate the model never repeats is an error"):
    val error = intercept[IllegalArgumentException]:
      Latent.discover(marginalize(mix.point.Z)(Mu ~ Normal(0f, 1f)))
    assert(error.getMessage.contains("never samples it"), error.getMessage)
