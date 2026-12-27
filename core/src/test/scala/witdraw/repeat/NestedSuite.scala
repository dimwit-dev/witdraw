package witdraw
package repeat

import dimwit.*
import dimwit.random.Random
import dimwit.stats.*
import scala.compiletime.testing.typeCheckErrors
import witdraw.inference.{Latent, NUTS}
import witdraw.marginal.{marginalize, sampleLast}

/** Plates and chains inside a plate. */
class NestedSuite extends munit.FunSuite:

  override val munitTimeout = scala.concurrent.duration.Duration(300, "s")

  override def beforeAll(): Unit = dimwit.initialize()

  trait Hospital derives Label
  trait Patient derives Label
  trait Visit derives Label
  trait Comp derives Label

  def logNormal(x: Double, m: Double, s: Double = 1): Double =
    -0.5 * math.pow((x - m) / s, 2) - math.log(s) - 0.5 * math.log(2 * math.Pi)

  def logSumExp(ls: Seq[Double]): Double =
    val m = ls.max
    m + math.log(ls.map(l => math.exp(l - m)).sum)

  def one(a: Array[Float]) = Tensor1(Axis[Hospital]).fromArray(a)
  def two(a: Array[Array[Float]]) = Tensor2(Axis[Hospital], Axis[Patient]).fromArray(a)

  // two hospitals with three patients each
  val a = Array(0.5f, -1f)
  val b = Array(Array(0.1f, 0.2f, 0.9f), Array(1f, 2f, 0.4f))
  val x = Array(Array(1f, 2f, 3f), Array(-1f, 0f, 1f))
  val y = Array(Array(1f, 0f, 0.5f), Array(0.3f, 1.2f, 2f))

  object study extends Model:
    object Mu extends Site[Tensor0[Float32]]
    object hospital extends Plate[Hospital], Model:
      object A extends Site[Tensor0[Float32]]
      object patient extends Plate[Patient], Model:
        object B extends Site[Tensor0[Float32]]
        object Y extends Site[Tensor0[Float32]]
        def apply(a: Tensor0[Float32], x: Tensor0[Float32])(using ItemContext) =
          val b = B ~ HalfNormal(0f, 1f)
          (b = b, y = Y ~ Normal(a + b * x, Tensor0(1f)))
      def apply(mu: Tensor0[Float32], x: Tensor1[Patient, Float32])(using ItemContext) =
        val a = A ~ Normal(mu, Tensor0(1f))
        val p = patient.repeatOver(x)(xi => patient(a, xi))
        (a = a, b = p.b, y = p.y)
    def apply(x: Tensor2[Hospital, Patient, Float32])(using ProbContext) =
      val mu = Mu ~ Normal(0f, 1f)
      val h = hospital.repeatOver(x)(xs => hospital(mu, xs))
      (mu = mu, a = h.a, b = h.b, y = h.y)

  import study.hospital
  import study.hospital.patient

  test("a site of a plate in a plate has the axes of both, the outer one first"):
    val (r, tr) = ForwardSampler.run(Random.Key(1))(withTrace(study(two(x))))
    val y: Tensor2[Hospital, Patient, Float32] = r.y
    assertEquals(y.shape.dimensions, List(2, 3))
    assertEquals(tr(patient.B).shape.dimensions, List(2, 3))
    assertEquals(
      tr.sites.map(_.name),
      Seq("study.Mu", "study.hospital.A", "study.hospital.patient.B", "study.hospital.patient.Y")
    )
    // all items are drawn independently
    assertEquals(r.b.toArray.flatten.distinct.length, 6)
    val errors = typeCheckErrors("patient.Y := Tensor1(Axis[Patient]).fromArray(Array(1f))")
    assert(errors.nonEmpty)

  test("the log-density is the one by hand, with data of its own for every inner item"):
    val byHand = logNormal(0.3, 0) + (0 to 1).map(i =>
      logNormal(a(i), 0.3) + (0 to 2).map(j =>
        math.log(2) + logNormal(b(i)(j), 0) + logNormal(y(i)(j), a(i) + b(i)(j) * x(i)(j))
      ).sum
    ).sum
    val lp = ModelScorer.run:
      observe(study.Mu := Tensor0(0.3f), hospital.A := one(a), patient.B := two(b), patient.Y := two(y)):
        study(two(x))
    assertEqualsDouble(lp.item.toDouble, byHand, 1e-3)

  test("forward runs follow the model: patients of a hospital share its mean"):
    val draws = ForwardSampler.sample(Random.Key(2), 2000)(study(two(Array.fill(2, 3)(0f))))
    val r = draws.map(d => (d.a.toArray, d.y.toArray))
    def mean(f: ((Array[Float], Array[Array[Float]])) => Float) = r.map(f).sum / r.size
    // cov(y_ij, y_ij') = var(a) = 2, and only var(mu) = 1 between hospitals
    assertEqualsFloat(mean((_, y) => y(0)(0) * y(0)(1)), 2f, 0.35f)
    assertEqualsFloat(mean((_, y) => y(0)(0) * y(1)(1)), 1f, 0.3f)

  test("sites of nested plates are latent, with their supports, and NUTS samples them"):
    val l = Latent.discover(observe(patient.Y := two(y))(study(two(x))))
    assertEquals(l.sites.map(_.name), Seq("study.Mu", "study.hospital.A", "study.hospital.patient.B"))
    val p = l.initWith(patient.B := two(b))
    l.result(p).b.toArray.flatten.zip(b.flatten).foreach((r, e) => assertEqualsFloat(r, e, 1e-4f))
    val chain = NUTS.adapt(l, Random.Key(3), l.init, numSteps = 100).sample(Random.Key(4), 50)
    assert(chain.samples.forall(_.b.toArray.flatten.forall(_ > 0f)))

  test("three plates in each other"):
    object deep extends Model:
      object h extends Plate[Hospital], Model:
        object p extends Plate[Patient], Model:
          object v extends Plate[Visit], Model:
            object Y extends Site[Tensor0[Float32]]
            def apply()(using ItemContext) = (y = Y ~ Normal(0f, 1f))
          def apply()(using ItemContext) = v.repeat(Axis[Visit] -> 4)(v())
        def apply()(using ItemContext) = p.repeat(Axis[Patient] -> 3)(p())
      def apply()(using ProbContext) = h.repeat(Axis[Hospital] -> 2)(h())
    val y: Tensor3[Hospital, Patient, Visit, Float32] = ForwardSampler.run(Random.Key(5))(deep()).y
    assertEquals(y.shape.dimensions, List(2, 3, 4))
    assertEqualsDouble(
      ModelScorer.run(observe(deep.h.p.v.Y := y)(deep())).item.toDouble,
      y.flatten.toArray.map(logNormal(_, 0)).sum,
      1e-3
    )

  // a walk for every hospital, from a level of its own
  object walks extends Model:
    object item extends Plate[Hospital], Model:
      object Level extends Site[Tensor0[Float32]]
      object step extends Markov[Visit], Model:
        object X extends Site[Tensor0[Float32]]
      def apply()(using ItemContext) =
        val level = Level ~ Normal(0f, 1f)
        val c = step.chain(Axis[Visit] -> 3)(
          first = (x = step.X ~ Normal(level, Tensor0(1f))),
          next = (x = step.X ~ Normal(step.prev(step.X), Tensor0(0.5f)))
        )
        (level = level, x = c.x)
    def apply()(using ProbContext) = item.repeat(Axis[Hospital] -> 2)(item())

  test("a chain in a plate is a chain for every item"):
    val path = Tensor2(Axis[Hospital], Axis[Visit]).fromArray(b)
    val byHand = (0 to 1).map(i =>
      logNormal(a(i), 0) + logNormal(b(i)(0), a(i)) + logNormal(b(i)(1), b(i)(0), 0.5) +
        logNormal(b(i)(2), b(i)(1), 0.5)
    ).sum
    val lp = ModelScorer.run(observe(walks.item.Level := one(a), walks.item.step.X := path)(walks()))
    assertEqualsDouble(lp.item.toDouble, byHand, 1e-3)
    // drawn step by step, in every item
    val draws = ForwardSampler.sample(Random.Key(6), 1000)(walks()).map(_.x.toArray)
    val steps = draws.map(d => d(1)(2) - d(1)(1))
    assertEqualsFloat(steps.map(s => s * s).sum / steps.size, 0.25f, 0.05f)

  // a label for every hospital, on which its patients, and a chain, depend
  object labelled extends Model:
    object h extends Plate[Hospital], Model:
      object Z extends Site[Tensor0[Int32]]
      object p extends Plate[Patient], Model:
        object K extends Site[Tensor0[Int32]]
        object Y extends Site[Tensor0[Float32]]
        def apply(z: Tensor0[Int32])(using ItemContext) =
          (y = Y ~ Normal(z.asFloat32, Tensor0(1f)))
        def withLabel()(using ItemContext) =
          val k = K ~ DiscreteUniform(0, 2)
          (y = Y ~ Normal(k.asFloat32, Tensor0(1f)))
      object s extends Markov[Visit], Model:
        object X extends Site[Tensor0[Float32]]
      def apply()(using ItemContext) =
        val z = Z ~ DiscreteUniform(0, 3)
        val y = p.repeat(Axis[Patient] -> 3)(p(z)).y
        val x = s.chain(Axis[Visit] -> 3)(
          first = (x = s.X ~ Normal(z.asFloat32, Tensor0(1f))),
          next = (x = s.X ~ Normal(s.prev(s.X) + z.asFloat32, Tensor0(1f)))
        ).x
        (z = z, y = y, x = x)
    def apply()(using ProbContext) = h.repeat(Axis[Hospital] -> 2)(h())
    def inner()(using ProbContext) = h.repeat(Axis[Hospital] -> 2)(h.p.repeat(Axis[Patient] -> 3)(h.p.withLabel()))

  test("a site of the outer plate is summed out, with the plate and the chain in its item"):
    import labelled.h
    val path = Tensor2(Axis[Hospital], Axis[Visit]).fromArray(b)
    def observed(using ProbContext) = observe(h.p.Y := two(y), h.s.X := path)(labelled())
    def joint(i: Int, z: Int) =
      -math.log(3) + y(i).map(logNormal(_, z)).sum + logNormal(b(i)(0), z) +
        logNormal(b(i)(1), b(i)(0) + z) + logNormal(b(i)(2), b(i)(1) + z)
    val byHand = (0 to 1).map(i => logSumExp((0 to 2).map(joint(i, _)))).sum
    assertEqualsDouble(ModelScorer.run(marginalize(h.Z)(observed)).item.toDouble, byHand, 1e-3)
    val zs = Tensor1(Axis[Hospital]).fromArray(Array(0, 2))
    assertEqualsDouble(
      ModelScorer.run(observe(h.Z := zs)(sampleLast(h.Z)(observed))).item.toDouble,
      joint(0, 0) + joint(1, 2),
      1e-3
    )
    // and drawn from the mixture, when the data are not observed
    assertEquals(ForwardSampler.run(Random.Key(7))(sampleLast(h.Z)(labelled())).y.shape.dimensions, List(2, 3))

  test("summing out a site of the inner plate is not supported yet"):
    val e = intercept[UnsupportedOperationException]:
      ModelScorer.run(marginalize(labelled.h.p.K)(observe(labelled.h.p.Y := two(y))(labelled.inner())))
    assert(e.getMessage.contains("'labelled.h.p', in 'labelled.h'"), e.getMessage)

  test("the code of an inner item that runs without the inner plate's repeat is an error"):
    object skips extends Model:
      object h extends Plate[Hospital], Model:
        object p extends Plate[Patient], Model:
          object Y extends Site[Tensor0[Float32]]
          def apply()(using ItemContext) = (y = Y ~ Normal(0f, 1f))
        def apply()(using ItemContext) = p()
      def apply()(using ProbContext) = h.repeat(Axis[Hospital] -> 2)(h())
    val e = intercept[Exception](ForwardSampler.run(Random.Key(8))(skips()))
    assert(e.getMessage.contains("call it through the plate, e.g. p.repeat(...)"), e.getMessage)

  test("a plate inside a chain is not supported yet"):
    object inChain extends Model:
      object s extends Markov[Visit], Model:
        object p extends Plate[Patient], Model:
          object Y extends Site[Tensor0[Float32]]
          def apply()(using ItemContext) = (y = Y ~ Normal(0f, 1f))
        def apply()(using StepContext) = p.repeat(Axis[Patient] -> 3)(p())
      def apply()(using ProbContext) = s.chain(Axis[Visit] -> 2)(first = s(), next = s())
    val e = intercept[Exception](ForwardSampler.run(Random.Key(9))(inChain()))
    assert(e.getMessage.contains("a plate inside a chain is not supported yet"), e.getMessage)

  test("a latent simplex in a plate within a plate is an error that says so"):
    object shares extends Model:
      object h extends Plate[Hospital], Model:
        object p extends Plate[Patient], Model:
          object T extends Site[Tensor1[Comp, Float32]]
          def apply()(using ItemContext) = (t = T ~ Dirichlet(Tensor1(Axis[Comp] -> 2).fill(1f)))
        def apply()(using ItemContext) = p.repeat(Axis[Patient] -> 3)(p())
      def apply()(using ProbContext) = h.repeat(Axis[Hospital] -> 2)(h())
    assertEquals(ForwardSampler.run(Random.Key(10))(shares()).t.shape.dimensions, List(2, 3, 2))
    val e = intercept[IllegalArgumentException](Latent.discover(shares()))
    assert(e.getMessage.contains("a simplex in a plate within a plate"), e.getMessage)
