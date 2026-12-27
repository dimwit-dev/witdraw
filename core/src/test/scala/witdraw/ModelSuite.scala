package witdraw

import dimwit.*
import dimwit.stats.*
import dimwit.tensortree.TreeOf.ops.*
import witdraw.inference.Latent

class ModelSuite extends munit.FunSuite:

  override def beforeAll(): Unit = dimwit.initialize()

  trait Time derives Label

  /** One media channel: a positive effect per unit of spend. */
  trait Channel extends Part:
    object Effect extends Site[Tensor0[Float32]]

    /** The contribution of the spend, and the channel's values. */
    def apply(spend: Tensor1[Time, Float32])(using ProbContext) =
      val effect = Effect ~ HalfNormal(0f, 1f)
      (output = spend *! effect, values = Channel.Values(effect))

  object Channel:
    case class Values(effect: Tensor0[Float32])

    // a record holds the values of one instance outside all plates, so it
    // gives observations only for such an instance, as the type of `c` says
    def observations(c: Channel { type Prefix = EmptyTuple }, x: Values) = Seq(c.Effect := x.effect)

  trait Media extends Part:
    object tv extends Channel, Model
    object radio extends Channel, Model
    object Noise extends Site[Tensor0[Float32]]

  object Media:
    case class Values(
        tv: Channel.Values,
        radio: Channel.Values,
        noise: Tensor0[Float32]
    )

    def observations(m: Media { type Prefix = EmptyTuple }, x: Values) =
      Channel.observations(m.tv, x.tv) ++ Channel.observations(m.radio, x.radio) :+ (m.Noise := x.noise)

  object Y extends Site[Tensor1[Time, Float32]]

  object media extends Media, Model
  object solo extends Channel, Model
  import media.{tv, radio, Noise}

  lazy val tvSpend = Tensor1(Axis[Time]).fromArray(Array(1f, 2f, 3f))
  lazy val radioSpend = Tensor1(Axis[Time]).fromArray(Array(0.5f, 0f, 1f))
  lazy val yData = Tensor1(Axis[Time]).fromArray(Array(1.2f, 2.1f, 3.5f))

  def model(using ProbContext) =
    val t = tv(tvSpend)
    val r = radio(radioSpend)
    val noise = Noise ~ HalfNormal(0f, 1f)
    val y = Y ~ Normal.isotropic(t.output + r.output, noise)
    (y = y, values = Media.Values(t.values, r.values, noise))

  test("sites are named by the path of their models"):
    assertEquals(tv.Effect.name, "media.tv.Effect")
    assertEquals(radio.Effect.name, "media.radio.Effect")
    assertEquals(Noise.name, "media.Noise")
    assertEquals(solo.Effect.name, "solo.Effect")
    assertEquals(media.path, List("media"))
    assertEquals(tv.path, List("media", "tv"))
    assertEquals(Y.name, "Y")
    assertEquals(NormalModel.Mu.name, "Mu")

  test("an instance that is not an object is named explicitly"):
    val regions = (0 until 2).map: i =>
      new Channel with Model:
        override def name = s"region$i"
    assertEquals(regions.map(_.Effect.name), Seq("region0.Effect", "region1.Effect"))

  test("a model can be used several times, each with its own sites"):
    assertNotEquals[SiteDef[?, ?], SiteDef[?, ?]](tv.Effect, radio.Effect)
    val (_, tr) = ForwardSampler.run(Key(0))(withTrace(model))
    assertEquals(tr.sites, Seq(tv.Effect, radio.Effect, Noise, Y))
    assertEquals(
      tr.toString,
      "Trace(media.tv.Effect, media.radio.Effect, media.Noise, Y)"
    )

  test("sites of models work with observe and Latent"):
    val latent = Latent.discover:
      observe(Y := yData)(model)
    assertEquals(latent.sites, Seq(tv.Effect, radio.Effect, Noise))
    val p = latent.initWith(
      tv.Effect := Tensor0(2f),
      radio.Effect := Tensor0(0.5f),
      Noise := Tensor0(1.5f)
    )
    val expected = ModelScorer.run:
      observe(
        tv.Effect := Tensor0(2f),
        radio.Effect := Tensor0(0.5f),
        Noise := Tensor0(1.5f),
        Y := yData
      )(model)
    assertEqualsFloat(latent.modelLogDensity(p).item, expected.item, 1e-4f)

  test("error messages name sites by their path"):
    val e = intercept[IllegalArgumentException]:
      ForwardSampler.run(Key(0)):
        withTrace:
          tv(tvSpend)
          tv(tvSpend)
    assert(e.getMessage.contains("'media.tv.Effect'"), e.getMessage)

  object standalone extends Model:
    object Effect extends Site[Tensor0[Float32]]
    def apply()(using ProbContext) = Effect ~ HalfNormal(0f, 1f)

  test("observing a model passed without calling it explains the mistake"):
    // `standalone` instead of `standalone()` compiles: a ProbProg that
    // returns the object and samples nothing
    val e = intercept[IllegalArgumentException]:
      ForwardSampler.run(Key(0)):
        observe(standalone.Effect := Tensor0(1f))(standalone)
    assert(e.getMessage.contains("samples no sites at all"), e.getMessage)
    assert(e.getMessage.contains("`m()`"), e.getMessage)
    // called, it works
    val ok = ForwardSampler.run(Key(0)):
      observe(standalone.Effect := Tensor0(1f))(standalone())
    assertEquals(ok.item, 1f)

  def mediaValues(tv: Float, radio: Float, noise: Float) =
    Media.Values(Channel.Values(Tensor0(tv)), Channel.Values(Tensor0(radio)), Tensor0(noise))

  test("a model returns its values as a typed record, in a forward run"):
    val (result, tr) = ForwardSampler.run(Key(0))(withTrace(model))
    assertEquals(result.values.tv.effect.item, tr(tv.Effect).item)
    assertEquals(result.values.noise.item, tr(Noise).item)

  test("a model returns its values as a typed record, in the posterior"):
    val latent = Latent.discover:
      observe(Y := yData)(model)
    // the record also gives the observations, e.g. for a starting point
    val p = latent.initWith(Media.observations(media, mediaValues(2f, 0.5f, 1.5f))*)
    val v = latent.result(p).values
    assertEqualsFloat(v.tv.effect.item, 2f, 1e-5f)
    assertEqualsFloat(v.radio.effect.item, 0.5f, 1e-5f)
    assertEqualsFloat(v.noise.item, 1.5f, 1e-5f)

  test("a record of values is a tensor tree, e.g. to average draws"):
    val draws = List(mediaValues(1f, 2f, 3f), mediaValues(3f, 4f, 5f))
    val mean = Tensor0(1f / draws.size) **! draws.reduce(_ ++ _)
    assertEqualsFloat(mean.tv.effect.item, 2f, 1e-6f)
    assertEqualsFloat(mean.radio.effect.item, 3f, 1e-6f)
    assertEqualsFloat(mean.noise.item, 4f, 1e-6f)
