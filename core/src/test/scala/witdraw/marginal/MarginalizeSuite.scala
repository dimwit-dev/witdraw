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

  lazy val latent = Latent.discover(marginalize(Z)(observe(X := xs)(model)))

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

  test("the result holds draws of the site from its posterior given the parameters, one per key"):
    val n = 400
    val p = latent.initWith(Mu := Tensor0(0.4f))
    val zs = Random.Key(7).split(n).map(k => latent.result(p, k).z.item)
    val counts = zs.groupMapReduce(identity)(_ => 1)(_ + _)
    posteriorByHand(0.4f).zipWithIndex.foreach: (prob, z) =>
      assertEqualsDouble(counts.getOrElse(z, 0).toDouble / n, prob, 0.07, s"z = $z")

  test("without a key, the result draws the site with a fixed key"):
    val p = latent.initWith(Mu := Tensor0(0.4f))
    assertEquals(Seq.fill(5)(latent.result(p).z.item).distinct.size, 1)

  test("when scoring, nothing is drawn: the result holds the site's most probable value"):
    for mu <- Seq(-2f, 0.4f, 3f) do
      val (r, _) = ModelScorer.runWithResult(observe(Mu := Tensor0(mu), X := xs)(marginalize(Z)(model)))
      val mode = posteriorByHand(mu).zipWithIndex.maxBy(_._1)._2
      assertEquals(r.z.item, mode, s"mu = $mu")

  test("the samples of a chain draw the site with a key of their own for each draw"):
    // a chain that stays at one position: its draws of z follow the posterior there
    val n = 400
    val p = latent.initWith(Mu := Tensor0(0.4f))
    val chain = inference.Chain(Seq.fill(n)(p -> ()), Random.Key(8))
    val counts = chain.samples.map(_.z.item).groupMapReduce(identity)(_ => 1)(_ + _)
    posteriorByHand(0.4f).zipWithIndex.foreach: (prob, z) =>
      assertEqualsDouble(counts.getOrElse(z, 0).toDouble / n, prob, 0.07, s"z = $z")
    // and the same chain gives the same samples
    assertEquals(chain.samples.map(_.z.item), chain.samples.map(_.z.item))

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

  test("a forward run draws from the model: the site summed out, then the others given it"):
    // compiled once: otherwise every run dispatches each operation on its own
    val run = jit((k: Random.Key) => ForwardSampler.run(k)(marginalize(Z)(model)))
    val runs = (0 until 150).map(i => run(Random.Key(i)))
    val counts = runs.groupMapReduce(_.z.item)(_ => 1)(_ + _)
    for z <- 0 to 2 do assertEqualsDouble(counts.getOrElse(z, 0) / 150.0, 1.0 / 3, 0.12, s"z = $z")
    // x is centred on mu + z, so z is close to the mean of x - mu
    val err = runs.map(r => math.abs((r.x.mean - r.mu).item - r.z.item)).sum / runs.size
    assert(err < 0.6, s"mean distance of z from mean(x) - mu: $err")

  test("summing out a site observed inside the block is an error"):
    val error = intercept[IllegalArgumentException]:
      Latent.discover(marginalize(Z)(observe(X := xs, Z := Tensor0(1))(model)))
    assert(error.getMessage.contains("observe it outside the block"), error.getMessage)

  test("a site summed out can be observed from outside: then it is observed"):
    val conditioned = Latent.discover(observe(Z := Tensor0(1))(marginalize(Z)(observe(X := xs)(model))))
    assertEquals(conditioned.sites.map(_.name), Seq("Mu"))
    val plain = Latent.discover(observe(X := xs, Z := Tensor0(1))(model))
    val p = conditioned.initWith(Mu := Tensor0(0.4f))
    assertEqualsDouble(
      conditioned.logDensity(p).item.toDouble,
      plain.logDensity(plain.initWith(Mu := Tensor0(0.4f))).item.toDouble,
      1e-5
    )
    assertEquals(conditioned.result(p).z.item, 1)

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

  test("in a plate, the site is summed out in every item: the log-density is the mixture by hand"):
    assertEquals(mixLatent.sites.map(_.name), Seq("mix.Locs"))
    for locs <- Seq(Array(-5f, 0f, 5f), Array(-4.5f, 0.5f, 4f)) do
      val p = mixLatent.initWith(mix.Locs := Tensor1(Axis[Comp]).fromArray(locs))
      assertEqualsDouble(mixLatent.logDensity(p).item.toDouble, mixByHand(locs), 1e-3)

  test("in a plate, the result holds each item's value"):
    val p = mixLatent.initWith(mix.Locs := Tensor1(Axis[Comp]).fromArray(Array(-5f, 0f, 5f)))
    // the components are far apart: each point's label is all but certain
    assertEquals(mixLatent.result(p).z.toArray.toSeq, Seq(0, 0, 1, 1, 1, 2, 2, 2, 2))

  test("in a plate, each item draws the site with a key of its own"):
    // the components are close: each point's label is uncertain, and the
    // labels of the items are drawn independently
    val p = mixLatent.initWith(mix.Locs := Tensor1(Axis[Comp]).fromArray(Array(0f, 0.01f, 0.02f)))
    val zs = Random.Key(9).split(20).flatMap(k => mixLatent.result(p, k).z.toArray.toSeq)
    val perItem = zs.grouped(9).toSeq.transpose
    // not all items agree in a draw, and each item varies over draws
    assert(zs.grouped(9).exists(_.distinct.size > 1), zs)
    assert(perItem.forall(_.distinct.size > 1), perItem)

  test("in a plate, a site summed out can be observed from outside"):
    val labels = Tensor1(Axis[Data]).fromArray(Array(0, 0, 1, 1, 1, 2, 2, 2, 2))
    val conditioned = Latent.discover(observe(mix.point.Z := labels)(marginalize(mix.point.Z)(mixObserved)))
    val plain = Latent.discover(observe(mix.point.Z := labels)(mixObserved))
    val locs = mix.Locs := Tensor1(Axis[Comp]).fromArray(Array(-4.5f, 0.5f, 4f))
    assertEqualsFloat(
      conditioned.logDensity(conditioned.initWith(locs)).item,
      plain.logDensity(plain.initWith(locs)).item,
      1e-4f
    )

  test("in a plate, NUTS samples the marginal model"):
    val (warmupKey, sampleKey) = Random.Key(5).split2()
    val t0 = System.nanoTime()
    val adapted = inference.NUTS.adapt(mixLatent, warmupKey, mixLatent.init, numSteps = 300)
    val chain = adapted.sample(sampleKey, 300)
    println(f"mixture with labels summed out, NUTS 300 + 300 steps: ${(System.nanoTime() - t0) / 1e9}%.1f s, " +
      s"divergences ${chain.numDivergent}")
    val means = chain.samples.map(_.locs.toArray).transpose.map(xs => xs.sum / xs.size)
    means.zip(Array(-5f, 0f, 5f)).foreach((m, t) => assertEqualsFloat(m, t, 0.8f))

  test("a site of a plate the model never repeats is an error"):
    val error = intercept[IllegalArgumentException]:
      Latent.discover(marginalize(mix.point.Z)(Mu ~ Normal(0f, 1f)))
    assert(error.getMessage.contains("never repeats its plate"), error.getMessage)
