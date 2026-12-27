package witdraw

import dimwit.*
import dimwit.random.Random
import dimwit.stats.*
import witdraw.inference.Latent
import witdraw.marginal.{marginalize, sampleLast}
import witdraw.repeat.{ItemContext, Markov, Plate}

class InterveneSuite extends munit.FunSuite:

  override val munitTimeout = scala.concurrent.duration.Duration(300, "s")

  override def beforeAll(): Unit = dimwit.initialize()

  trait Item derives Label
  trait Time derives Label

  def t(x: Float) = Tensor0(x)
  val one = 1f

  def logPdf(x: Double, mu: Double): Double = -0.5 * math.log(2 * math.Pi) - 0.5 * math.pow(x - mu, 2)

  /** Z is a common cause of X and Y, W comes before all of them. */
  object confounded extends Model:
    object W extends Site[Tensor0[Float32]]
    object Z extends Site[Tensor0[Bool]]
    object X extends Site[Tensor0[Float32]]
    object Y extends Site[Tensor0[Float32]]
    def apply()(using ProbContext) =
      val w = W ~ Normal(t(0f), t(one))
      val z = Z ~ Bernoulli(Prob(t(0.3f)))
      val shift = where(z, t(2f), t(-1f))
      val x = X ~ Normal(shift + w, t(one))
      (w = w, z = z, x = x, y = Y ~ Normal(x + shift, t(one)))

  import confounded.{W, X, Y, Z}

  val (w, x, y) = (0.5f, 1.5f, 2f)

  /** `p(w) p(y | do(x))`, by hand. */
  val effect: Double =
    logPdf(w, 0) + math.log(0.3 * math.exp(logPdf(y, x + 2)) + 0.7 * math.exp(logPdf(y, x - 1)))

  test("the rest of the model sees the value, and the site is no longer sampled"):
    val (r, tr) = ForwardSampler.run(Random.Key(0))(withTrace(intervene(X := t(100f))(confounded())))
    assertEquals(r.x.item, 100f)
    assert(math.abs(r.y.item - 100f) < 10f)
    assertEquals(tr.sites, Seq[SiteDef[?, ?]](W, Z, Y))
    // the values of its causes are those drawn without regard to it
    assert(math.abs(r.w.item) < 6f)

  test("the density lacks the factor of the site, which observe keeps"):
    val at = Seq(W := t(w), Z := Tensor0(true), Y := t(y))
    val without = logPdf(w, 0) + math.log(0.3) + logPdf(y, x + 2)
    for lp <- Seq(
        ModelScorer.run(observe(at*)(intervene(X := t(x))(confounded()))),
        ModelScorer.run(intervene(X := t(x))(observe(at*)(confounded())))
      )
    do assertEqualsDouble(lp.item.toDouble, without, 1e-3)
    val observed = ModelScorer.run(observe((at :+ (X := t(x)))*)(confounded()))
    assertEqualsDouble(observed.item.toDouble, without + logPdf(x, 2 + w), 1e-3)

  test("with the common cause summed out, the density is that of the causal effect"):
    val lp = ModelScorer.run(marginalize(Z)(observe(W := t(w), Y := t(y))(intervene(X := t(x))(confounded()))))
    assertEqualsDouble(lp.item.toDouble, effect, 1e-3)

  test("to intervene on a site after its cause is summed out, or sampled last, is an error"):
    for program <- Seq[ProbProg[Any]](
        intervene(X := t(x))(marginalize(Z)(confounded())),
        intervene(X := t(x))(sampleLast(Z)(confounded())),
        // drawn given its effects, it is not what the model says either
        intervene(Z := Tensor0(true))(sampleLast(Z)(confounded()))
      )
    do
      val e = intercept[IllegalArgumentException](ForwardSampler.run(Random.Key(0))(program))
      assert(e.getMessage.contains("Intervene on the model first"), e.getMessage)

  test("a site sampled before the one summed out can still be intervened on"):
    val at = Seq(X := t(x), Y := t(y))
    val outside = ModelScorer.run(observe(at*)(intervene(W := t(w))(marginalize(Z)(confounded()))))
    val inside = ModelScorer.run(observe(at*)(marginalize(Z)(intervene(W := t(w))(confounded()))))
    assertEqualsFloat(outside.item, inside.item, 1e-4f)

  test("at the draws of a posterior, the effect is that of the parameters"):
    val latent = Latent.discover(marginalize(Z)(observe(X := t(x), Y := t(y))(confounded())))
    val chain = inference.Chain(Seq.fill(5)(latent.initWith(W := t(w)) -> ()), Random.Key(1))
    val samples = chain.samplesOf(Random.Key(2), intervene(X := t(50f))(confounded()))
    assert(samples.forall(s => s.w.item == w && s.x.item == 50f && math.abs(s.y.item - 50f) < 10f))
    assertEquals(samples.map(_.y.item).distinct.size, 5)

  /** The confounded model, for every item. */
  object items extends Model:
    object item extends Plate[Item], Model:
      object Z extends Site[Tensor0[Bool]]
      object X extends Site[Tensor0[Float32]]
      object Y extends Site[Tensor0[Float32]]
      def apply()(using ItemContext) =
        val z = Z ~ Bernoulli(Prob(t(0.3f)))
        val shift = where(z, t(2f), t(-1f))
        val x = X ~ Normal(shift, t(one))
        (x = x, y = Y ~ Normal(x + shift, t(one)))
    def apply(n: Int)(using ProbContext) = item.repeat(Axis[Item] -> n)(item())

  test("in a plate, the site is set in every item"):
    val (xs, ys) = (Array(1.5f, -0.5f, 0.2f), Array(2f, 0.3f, -1f))
    def v(a: Array[Float]) = Tensor1(Axis[Item]).fromArray(a)
    val lp = ModelScorer.run:
      marginalize(items.item.Z)(observe(items.item.Y := v(ys))(intervene(items.item.X := v(xs))(items(3))))
    val byHand = xs.zip(ys).map((x, y) => math.log(0.3 * math.exp(logPdf(y, x + 2)) + 0.7 * math.exp(logPdf(y, x - 1)))).sum
    assertEqualsDouble(lp.item.toDouble, byHand, 1e-3)
    val e = intercept[IllegalArgumentException]:
      ForwardSampler.run(Random.Key(0))(intervene(items.item.X := v(xs))(marginalize(items.item.Z)(items(3))))
    assert(e.getMessage.contains("Intervene on the model first"), e.getMessage)

  test("the check also holds for a cause summed out inside the code of an item"):
    object Hidden extends Site[Tensor0[Bool]]
    object inside extends Model:
      object item extends Plate[Item], Model:
        object X extends Site[Tensor0[Float32]]
        object Y extends Site[Tensor0[Float32]]
        def apply()(using ItemContext) =
          marginalize(Hidden):
            val shift = where(Hidden ~ Bernoulli(Prob(t(0.3f))), t(2f), t(-1f))
            val x = X ~ Normal(shift, t(one))
            Y ~ Normal(x + shift, t(one))
          (done = t(0f))
      def apply(n: Int)(using ProbContext) = item.repeat(Axis[Item] -> n)(item())
    val e = intercept[IllegalArgumentException]:
      ForwardSampler.run(Random.Key(0)):
        intervene(inside.item.X := Tensor1(Axis[Item]).fromArray(Array(1f, 2f)))(inside(2))
    assert(e.getMessage.contains("Intervene on the model first"), e.getMessage)

  test("in a chain, the site is set in every step"):
    object chain extends Model:
      object step extends Markov[Time], Model:
        object X extends Site[Tensor0[Float32]]
        object Y extends Site[Tensor0[Float32]]
      def y(x: Tensor0[Float32])(using ProbContext) = step.Y ~ Normal(x, t(one))
      def apply(n: Int)(using ProbContext) =
        step.chain(Axis[Time] -> n)(
          first = (y = y(step.X ~ Normal(t(0f), t(one)))),
          next = (y = y(step.X ~ Normal(step.prev(step.X), t(one))))
        )
    val (xs, ys) = (Array(1f, 5f, -3f), Array(1.5f, 4f, -3f))
    def v(a: Array[Float]) = Tensor1(Axis[Time]).fromArray(a)
    val lp = ModelScorer.run(observe(chain.step.Y := v(ys))(intervene(chain.step.X := v(xs))(chain(3))))
    assertEqualsDouble(lp.item.toDouble, xs.zip(ys).map((x, y) => logPdf(y, x)).sum, 1e-3)

  test("errors: an observed site, a site given twice, a site the model never samples"):
    object Other extends Site[Tensor0[Float32]]
    def message(program: ProbProg[Any]) =
      intercept[IllegalArgumentException](ForwardSampler.run(Random.Key(0))(program)).getMessage
    assert(message(intervene(X := t(x))(observe(X := t(x))(confounded()))).contains("fixed already"))
    assert(message(intervene(X := t(x), X := t(y))(confounded())).contains("more than once"))
    assert(message(intervene(Other := t(x))(confounded())).contains("never samples it"))
    // the program has no such site any more
    assert(message(observe(X := t(x))(intervene(X := t(x))(confounded()))).contains("never samples it"))
