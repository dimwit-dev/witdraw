package witdraw
package repeat

import dimwit.*
import dimwit.random.Random
import dimwit.stats.*
import witdraw.inference.Latent

class PlateSuite extends munit.FunSuite:

  override val munitTimeout = scala.concurrent.duration.Duration(300, "s")

  override def beforeAll(): Unit = dimwit.initialize()

  trait Data derives Label
  trait Comp derives Label

  object mixture extends Model:
    object Theta extends Site[Tensor1[Comp, Float32]]
    object Mu extends Site[Tensor1[Comp, Float32]]

    // the box: one data point
    object point extends Plate[Data], Model:
      object Z extends Site[Tensor0[Int32]]
      object Y extends Site[Tensor0[Float32]]

      def apply(theta: Tensor1[Comp, Float32], mu: Tensor1[Comp, Float32])(using ItemContext) =
        val z = Z ~ Categorical(Prob(theta))
        val y = Y ~ Normal(mu.select(Axis[Comp].at(z)), Tensor0(0.1f))
        (z = z, y = y)

    def apply(n: Int)(using ProbContext) =
      val theta = Theta ~ Dirichlet(Tensor1(Axis[Comp]).fromArray(Array(5f, 5f, 5f)))
      val mu = Mu ~ Normal.isotropic(Tensor1(Axis[Comp]).fromArray(Array(-5f, 0f, 5f)), 0.01f)
      val pts = point.repeat(Axis[Data] -> n)(point(theta, mu))
      (theta = theta, mu = mu, z = pts.z, y = pts.y)

  import mixture.point.{Z, Y}

  test("a plate's sites are stacked along its axis, and named by its path"):
    val (r, tr) = ForwardSampler.run(Random.Key(0))(withTrace(mixture(7)))
    assertEquals(r.z.shape.dimensions, List(7))
    assertEquals(r.y.shape.dimensions, List(7))
    assertEquals(tr.sites.map(_.name), Seq("mixture.Theta", "mixture.Mu", "mixture.point.Z", "mixture.point.Y"))
    assertEquals(tr(Z).shape.dimensions, List(7))

  test("items are drawn independently, and each item uses its own values"):
    val r = ForwardSampler.run(Random.Key(1))(mixture(200))
    val z = r.z.toArray
    val y = r.y.toArray
    val mu = r.mu.toArray
    assertEquals(z.distinct.sorted.toSeq, Seq(0, 1, 2))
    // y_n is near mu(z_n), for every n: the item saw its own z
    for n <- z.indices do assert(math.abs(y(n) - mu(z(n))) < 1f, s"item $n: y=${y(n)}, mu(z)=${mu(z(n))}")

  test("the same key gives the same draws"):
    val a = ForwardSampler.run(Random.Key(2))(mixture(20))
    val b = ForwardSampler.run(Random.Key(2))(mixture(20))
    assertEquals(a.z.toArray.toSeq, b.z.toArray.toSeq)

  test("the labels follow theta"):
    val r = ForwardSampler.run(Random.Key(3))(mixture(5000))
    val z = r.z.toArray
    val theta = r.theta.toArray
    for k <- 0 until 3 do
      val freq = z.count(_ == k).toFloat / z.length
      assert(math.abs(freq - theta(k)) < 0.03f, s"component $k: frequency $freq, theta ${theta(k)}")

  test("observe sets a plate site as a whole"):
    val yData = Tensor1(Axis[Data]).fromArray(Array(-5f, 5f, 5f, 0f))
    val (r, tr) = ForwardSampler.run(Random.Key(4))(withTrace(observe(Y := yData)(mixture(4))))
    assertEquals(r.y.toArray.toSeq, yData.toArray.toSeq)
    assertEquals(tr.fixedSites, Seq(Y))
    assertEquals(tr.latentSites.map(_.name), Seq("mixture.Theta", "mixture.Mu", "mixture.point.Z"))

  test("ModelScorer scores a plate site as the sum over its items"):
    val theta = Tensor1(Axis[Comp]).fromArray(Array(0.2f, 0.3f, 0.5f))
    val mu = Tensor1(Axis[Comp]).fromArray(Array(-5f, 0f, 5f))
    val z = Array(0, 2, 2, 1)
    val y = Array(-4.95f, 5.1f, 4.9f, 0.05f)
    val score = ModelScorer.run:
      observe(
        mixture.Theta := theta,
        mixture.Mu := mu,
        Z := Tensor1(Axis[Data]).fromArray(z),
        Y := Tensor1(Axis[Data]).fromArray(y)
      )(mixture(4))
    val expected =
      Dirichlet(Tensor1(Axis[Comp]).fromArray(Array(5f, 5f, 5f))).logProb(theta).asFloat.item +
        Normal.isotropic(Tensor1(Axis[Comp]).fromArray(Array(-5f, 0f, 5f)), 0.01f).logProb(mu).asFloat.item +
        z.indices.map { n =>
          math.log(theta.toArray(z(n))).toFloat +
            Normal(Tensor0(mu.toArray(z(n))), Tensor0(0.1f)).logProb(Tensor0(y(n))).asFloat.item
        }.sum
    assertEqualsFloat(score.item, expected, 1e-3f)

  test("ForwardSampler.sample runs the plate for every draw, vectorised"):
    val draws = ForwardSampler.sample(Random.Key(5), 10)(mixture(6))
    assertEquals(draws.size, 10)
    assertEquals(draws.map(_.z.shape.dimensions).distinct, Seq(List(6)))
    assert(draws.map(_.z.toArray.toSeq).distinct.size > 1)

  test("repeatOver gives each item its own entry of the data"):
    object line extends Plate[Data], Model:
      object Y extends Site[Tensor0[Float32]]
      def apply(x: Tensor0[Float32])(using ItemContext) = (y = Y ~ Normal(x * Tensor0(2f), Tensor0(0.01f)))
    val x = Tensor1(Axis[Data]).fromArray(Array(1f, 2f, 3f))
    val r = ForwardSampler.run(Random.Key(6))(line.repeatOver(x)(xi => line(xi)))
    r.y.toArray.zip(Array(2f, 4f, 6f)).foreach((a, b) => assertEqualsFloat(a, b, 0.1f))

  trait Feature derives Label

  // the quickstart regression, as it is written today: Y holds all data points
  object regression extends Model:
    object Alpha extends Site[Tensor0[Float32]]
    object Beta extends Site[Tensor1[Feature, Float32]]
    object Sigma extends Site[Tensor0[Float32]]
    object Y extends Site[Tensor1[Data, Float32]]

    def apply(x: Tensor2[Data, Feature, Float32])(using ProbContext) =
      val alpha = Alpha ~ Normal(0f, 10f)
      val beta = Beta ~ Normal.isotropic(Tensor1(x.extent(Axis[Feature])).fill(0f), 10f)
      val sigma = Sigma ~ HalfNormal(0f, 5f)
      val y = Y ~ Normal.isotropic(x.dot(Axis[Feature])(beta) +! alpha, sigma)
      (alpha = alpha, beta = beta, sigma = sigma, y = y)

  // the same regression with a plate: the box holds one data point
  object plateRegression extends Model:
    object Alpha extends Site[Tensor0[Float32]]
    object Beta extends Site[Tensor1[Feature, Float32]]
    object Sigma extends Site[Tensor0[Float32]]

    object point extends Plate[Data], Model:
      object Y extends Site[Tensor0[Float32]]

      def apply(x: Tensor1[Feature, Float32], alpha: Tensor0[Float32], beta: Tensor1[Feature, Float32], sigma: Tensor0[Float32])(using ItemContext) =
        (y = Y ~ Normal(x.dot(Axis[Feature])(beta) + alpha, sigma))

    def apply(x: Tensor2[Data, Feature, Float32])(using ProbContext) =
      val alpha = Alpha ~ Normal(0f, 10f)
      val beta = Beta ~ Normal.isotropic(Tensor1(x.extent(Axis[Feature])).fill(0f), 10f)
      val sigma = Sigma ~ HalfNormal(0f, 5f)
      val pts = point.repeatOver(x)(xn => point(xn, alpha, beta, sigma))
      (alpha = alpha, beta = beta, sigma = sigma, y = pts.y)

  test("a regression with a plate has the same types and log-density as the vectorised one"):
    val x = Tensor2(Axis[Data], Axis[Feature]).fromArray(Array(Array(1f, 0f), Array(0f, 1f), Array(1f, 1f)))
    val yData = Tensor1(Axis[Data]).fromArray(Array(1.5f, -0.5f, 1.2f))
    val (alpha, beta, sigma) =
      (Tensor0(0.3f), Tensor1(Axis[Feature]).fromArray(Array(1f, -1f)), Tensor0(0.8f))
    val vectorised = ModelScorer.run:
      val m = regression
      observe(m.Alpha := alpha, m.Beta := beta, m.Sigma := sigma, m.Y := yData)(m(x))
    val plated = ModelScorer.run:
      val m = plateRegression
      observe(m.Alpha := alpha, m.Beta := beta, m.Sigma := sigma, m.point.Y := yData)(m(x))
    assertEqualsFloat(plated.item, vectorised.item, 1e-4f)
    // the result has the same type: y is a Tensor1[Data, Float32] in both
    val r: (alpha: Tensor0[Float32], beta: Tensor1[Feature, Float32], sigma: Tensor0[Float32], y: Tensor1[Data, Float32]) =
      ForwardSampler.run(Random.Key(8))(plateRegression(x))
    assertEquals(r.y.shape.dimensions, List(3))

  trait Group derives Label

  // a reusable model, used outside and inside a plate
  trait Linear extends Part:
    object Weights extends Site[Tensor1[Feature, Float32]]
    def apply(x: Tensor1[Feature, Float32])(using ProbContext) =
      val w = Weights ~ Normal.isotropic(Tensor1(x.extent(Axis[Feature])).fill(0f), 1f)
      (weights = w, out = x.dot(Axis[Feature])(w))

  object hierarchical extends Model:
    object global extends Linear, Model
    object group extends Plate[Group], Model:
      object Y extends Site[Tensor0[Float32]]

      // the same part in the plate: weights per group
      object effect extends Linear, Model

      def apply(x: Tensor1[Feature, Float32], shared: Tensor0[Float32])(using ItemContext) =
        val e = effect(x)
        (weights = e.weights, y = Y ~ Normal(shared + e.out, Tensor0(0.1f)))

    def apply(x: Tensor1[Feature, Float32], nGroups: Int)(using ProbContext) =
      val g = global(x)
      val groups = group.repeat(Axis[Group] -> nGroups)(group(x, g.out))
      (global = g.weights, perGroup = groups.weights, y = groups.y)

  lazy val xFeatures = Tensor1(Axis[Feature]).fromArray(Array(1f, 2f))

  test("a model declared in a plate has its own values for every item"):
    val (r, tr) = ForwardSampler.run(Random.Key(9))(withTrace(hierarchical(xFeatures, 4)))
    assertEquals(r.global.shape.dimensions, List(2))
    assertEquals(r.perGroup.shape.dimensions, List(4, 2))
    assertEquals(
      tr.sites.map(_.name),
      Seq("hierarchical.global.Weights", "hierarchical.group.effect.Weights", "hierarchical.group.Y")
    )
    assert(r.perGroup.toArray.map(_.toSeq).distinct.size > 1, "the groups have different weights")

  test("a site in a plate is observed with its values for all items, as its type says"):
    val w: hierarchical.group.effect.Weights.All =
      Tensor2(Axis[Group], Axis[Feature]).fromArray(Array(Array(1f, 0f), Array(0f, 1f), Array(1f, 1f)))
    val r = ForwardSampler.run(Random.Key(10)):
      observe(hierarchical.group.effect.Weights := w)(hierarchical(xFeatures, 3))
    assertEquals(r.perGroup.toArray.map(_.toSeq).toSeq, w.toArray.map(_.toSeq).toSeq)

  test("a value for one item does not compile where all items are needed"):
    val plateSite = compileErrors("mixture.point.Y := Tensor0(1f)")
    // the expected type is the stacked one: the plate's axis, via its prefix, in front
    assert(plateSite.contains("mixture.point.Prefix, EmptyTuple"), plateSite)
    val nested = compileErrors("hierarchical.group.effect.Weights := Tensor1(Axis[Feature]).fromArray(Array(1f, 2f))")
    assert(nested.contains("hierarchical.group.effect.Prefix"), nested)
    // outside plates, a site's value is as declared
    assertNoDiff(compileErrors("hierarchical.global.Weights := xFeatures"), "")

  // a part made of parts
  trait Outcome extends Part:
    object mean extends Linear, Model
    object scale extends Linear, Model
    def apply(x: Tensor1[Feature, Float32])(using ProbContext) =
      (mean = mean(x).weights, scale = scale(x).weights)

  object outcomes extends Model:
    object single extends Outcome, Model
    object perGroup extends Plate[Group], Model:
      object outcome extends Outcome, Model
      def apply(x: Tensor1[Feature, Float32])(using ItemContext) = outcome(x)
    def apply(x: Tensor1[Feature, Float32])(using ProbContext) =
      (single = single(x), perGroup = perGroup.repeat(Axis[Group] -> 3)(perGroup(x)))

  test("a part made of parts has the values and types of the place it is used in"):
    val (r, tr) = ForwardSampler.run(Random.Key(12))(withTrace(outcomes(xFeatures)))
    assertEquals(r.single.mean.shape.dimensions, List(2))
    assertEquals(r.perGroup.scale.shape.dimensions, List(3, 2))
    assertEquals(
      tr.sites.map(_.name),
      Seq(
        "outcomes.single.mean.Weights",
        "outcomes.single.scale.Weights",
        "outcomes.perGroup.outcome.mean.Weights",
        "outcomes.perGroup.outcome.scale.Weights"
      )
    )
    val w = Tensor(Shape2(Axis[Group] -> 3, Axis[Feature] -> 2)).fill(0f)
    // types check, inside and outside the plate
    val _: Observation[?, ?] = outcomes.perGroup.outcome.mean.Weights := w
    val _: Observation[?, ?] = outcomes.single.mean.Weights := xFeatures

  test("an object that extends a part but not Model does not compile"):
    val errors = compileErrors("object lonely extends Linear")
    assert(errors.contains("alsoExtendModel"), errors)

  test("a plate that does not extend Model, or is also a part, does not compile"):
    val lonely = compileErrors("object lonely extends Plate[Group]")
    assert(lonely.contains("alsoExtendModel"), lonely)
    val both = compileErrors("object both extends Plate[Group], Linear, Model")
    assert(both.contains("addsAxis"), both)

  // a plate written once, as a trait, and used in two places
  trait Effects extends Plate[Group]:
    object Effect extends Site[Tensor0[Float32]]
    def apply()(using ItemContext) = (effect = Effect ~ Normal(0f, 1f))

  object twoPlaces extends Model:
    object top extends Effects, Model
    object region extends Plate[Data], Model:
      object nested extends Linear, Model
      def apply(x: Tensor1[Feature, Float32])(using ItemContext) = (w = nested(x).weights)
    def apply()(using ProbContext) = top.repeat(Axis[Group] -> 3)(top())

  test("a plate can be written as a trait and used like a part"):
    val (r, tr) = ForwardSampler.run(Random.Key(13))(withTrace(twoPlaces()))
    assertEquals(r.effect.shape.dimensions, List(3))
    assertEquals(tr.sites.map(_.name), Seq("twoPlaces.top.Effect"))
    // types check: the plate's axis, and that of a plate around a part
    val _: Observation[Tuple1[Group], Float32] = twoPlaces.top.Effect := Tensor1(Axis[Group]).fromArray(Array(1f, 2f, 3f))
    val _: Observation[(Data, Feature), Float32] =
      twoPlaces.region.nested.Weights := Tensor(Shape2(Axis[Data] -> 2, Axis[Feature] -> 2)).fill(0f)

  // a reusable trait that extends Model: its instances are fixed outside all plates
  trait FixedLinear extends Model:
    object Weights extends Site[Tensor1[Feature, Float32]]
    def apply(x: Tensor1[Feature, Float32])(using ProbContext) =
      Weights ~ Normal.isotropic(Tensor1(x.extent(Axis[Feature])).fill(0f), 1f)

  test("an instance of a trait that extends Model is an error inside a plate"):
    object misplaced extends Model:
      object g extends Plate[Group], Model:
        object effect extends FixedLinear
        def apply()(using ItemContext) = (w = effect(Tensor1(Axis[Feature]).fromArray(Array(1f, 2f))))
      def apply()(using ProbContext) = g.repeat(Axis[Group] -> 2)(g())
    val e = intercept[Exception](ForwardSampler.run(Random.Key(11))(misplaced()))
    assert(e.getMessage.contains("Make the trait extend Part"), e.getMessage)

  object Outer extends witdraw.Site[Tensor0[Float32]]

  test("a site of the model sampled inside a plate is an error"):
    object bad extends Plate[Data], Model:
      def apply()(using ItemContext) = (x = Outer ~ Normal(0f, 1f))
    val e = intercept[Exception](ForwardSampler.run(Random.Key(7))(bad.repeat(Axis[Data] -> 3)(bad())))
    assert(e.getMessage.contains("not declared in the plate"), e.getMessage)

  test("the code of one item cannot run outside its plate"):
    val errors = compileErrors("ForwardSampler.run(Random.Key(0))(mixture.point(Tensor1(Axis[Comp]).fromArray(Array(1f)), Tensor1(Axis[Comp]).fromArray(Array(0f))))")
    assert(errors.contains("code of one item of a plate"), errors)

  trait School derives Label
  trait Obs derives Label

  // eight schools, with a mean and a scale for every school
  object schools extends Model:
    object Mu extends Site[Tensor0[Float32]]
    object Tau extends Site[Tensor0[Float32]]

    object school extends Plate[School], Model:
      object Theta extends Site[Tensor0[Float32]]
      object S extends Site[Tensor0[Float32]]
      object Y extends Site[Tensor1[Obs, Float32]]

      def apply(y: Tensor1[Obs, Float32], mu: Tensor0[Float32], tau: Tensor0[Float32])(using ItemContext) =
        val theta = Theta ~ Normal(mu, tau)
        val s = S ~ HalfNormal(0f, 1f)
        val yy = Y ~ Normal.isotropic(Tensor1(y.extent(Axis[Obs])).fill(0f) +! theta, s)
        (theta = theta, s = s, y = yy)

    def apply(y: Tensor2[School, Obs, Float32])(using ProbContext) =
      val mu = Mu ~ Normal(0f, 5f)
      val tau = Tau ~ HalfNormal(0f, 5f)
      val r = school.repeatOver(y)(yj => school(yj, mu, tau))
      (mu = mu, tau = tau, theta = r.theta, s = r.s)

  lazy val schoolData = Tensor2(Axis[School], Axis[Obs]).fromArray(
    Array(Array(1f, 1.5f, 0.5f), Array(-2f, -1f, -1.5f), Array(4f, 3.5f, 4.5f), Array(0f, 0.2f, -0.2f))
  )

  def schoolsObserved(using ProbContext) = observe(schools.school.Y := schoolData)(schools(schoolData))

  // the same model, vectorised: every site holds all schools
  object schoolsVectorised extends Model:
    object Mu extends Site[Tensor0[Float32]]
    object Tau extends Site[Tensor0[Float32]]
    object Theta extends Site[Tensor1[School, Float32]]
    object S extends Site[Tensor1[School, Float32]]
    object Y extends Site[Tensor2[School, Obs, Float32]]

    def apply(y: Tensor2[School, Obs, Float32])(using ProbContext) =
      val mu = Mu ~ Normal(0f, 5f)
      val tau = Tau ~ HalfNormal(0f, 5f)
      val zeros = Tensor1(y.extent(Axis[School])).fill(0f)
      val theta = Theta ~ Normal(zeros +! mu, zeros +! tau)
      val s = S ~ HalfNormal(zeros, zeros +! Tensor0(1f))
      Y ~ Normal(theta.broadcastTo(y.shape), s.broadcastTo(y.shape))
      (mu = mu, tau = tau, theta = theta, s = s)

  def schoolsVectorisedObserved(using ProbContext) =
    observe(schoolsVectorised.Y := schoolData)(schoolsVectorised(schoolData))

  test("plate sites are latent, with their supports stacked along the plate's axis"):
    import schools.{Mu, Tau, school}
    val latent = Latent.discover(schoolsObserved)
    assertEquals(latent.sites.map(_.name), Seq("schools.Mu", "schools.Tau", "schools.school.Theta", "schools.school.S"))
    val theta = Tensor1(Axis[School]).fromArray(Array(1f, -1.5f, 4f, 0f))
    val s = Tensor1(Axis[School]).fromArray(Array(0.5f, 0.6f, 0.7f, 0.2f))
    val p = latent.initWith(Mu := Tensor0(0.5f), Tau := Tensor0(2f), school.Theta := theta, school.S := s)
    val r = latent.result(p)
    r.theta.toArray.zip(theta.toArray).foreach((a, b) => assertEqualsFloat(a, b, 1e-5f))
    r.s.toArray.zip(s.toArray).foreach((a, b) => assertEqualsFloat(a, b, 1e-5f))
    val expected = ModelScorer.run:
      observe(Mu := Tensor0(0.5f), Tau := Tensor0(2f), school.Theta := theta, school.S := s)(schoolsObserved)
    assertEqualsFloat(latent.modelLogDensity(p).item, expected.item, 1e-3f)
    // Tau and every S are exp of their unconstrained values
    val jacobian = math.log(2) + s.toArray.map(x => math.log(x)).sum
    assertEqualsFloat((latent.logDensity(p) - latent.modelLogDensity(p)).item, jacobian.toFloat, 1e-4f)
    // and the vectorised model has the same density, Jacobian included
    val m = schoolsVectorised
    val vectorised = Latent.discover(schoolsVectorisedObserved)
    val q = vectorised.initWith(m.Mu := Tensor0(0.5f), m.Tau := Tensor0(2f), m.Theta := theta, m.S := s)
    assertEqualsFloat(latent.logDensity(p).item, vectorised.logDensity(q).item, 1e-3f)

  test("NUTS samples the latent sites of a plate"):
    val (warmupKey, sampleKey) = Random.Key(10).split2()
    def timed[A](name: String)(run: => A): A =
      val t0 = System.nanoTime()
      val a = run
      println(f"$name NUTS, 300 warmup + 300 draws: ${(System.nanoTime() - t0) / 1e9}%.1f s")
      a
    // the vectorised model, for comparison
    timed("vectorised"):
      val latent = Latent.discover(schoolsVectorisedObserved)
      inference.NUTS.adapt(latent, warmupKey, latent.init, numSteps = 300).sample(sampleKey, 300)
    val latent = Latent.discover(schoolsObserved)
    val chain = timed("plate"):
      inference.NUTS.adapt(latent, warmupKey, latent.init, numSteps = 300).sample(sampleKey, 300)
    val means = chain.samples.map(_.theta.toArray).transpose.map(xs => xs.sum / xs.size)
    // each school's mean is near its data, shrunk a little towards the others
    means.zip(Array(1f, -1.5f, 4f, 0f)).foreach((m, d) => assertEqualsFloat(m, d, 0.6f))

  test("a support whose bound differs between items is stacked"):
    object bounded extends Plate[Data], Model:
      object U extends Site[Tensor0[Float32]]
      def apply(hi: Tensor0[Float32])(using ItemContext) = (u = U ~ Uniform(Tensor0(0f), hi))
    val his = Array(1f, 2f, 3f)
    val latent = Latent.discover(bounded.repeatOver(Tensor1(Axis[Data]).fromArray(his))(bounded(_)))
    val us = Array(0.5f, 1f, 2.5f)
    val p = latent.initWith(bounded.U := Tensor1(Axis[Data]).fromArray(us))
    latent.result(p).u.toArray.zip(us).foreach((a, b) => assertEqualsFloat(a, b, 1e-4f))
    // log-Jacobian of u = hi·σ(z): log(hi·v·(1-v)), with v = u / hi
    val jacobian = us.zip(his).map((u, hi) => math.log(hi * (u / hi) * (1 - u / hi))).sum
    assertEqualsFloat((latent.logDensity(p) - latent.modelLogDensity(p)).item, jacobian.toFloat, 1e-3f)
