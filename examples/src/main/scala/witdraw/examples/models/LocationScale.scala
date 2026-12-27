package witdraw.examples.models

import dimwit.*
import dimwit.stats.*
import dimwit.tensortree.TreeOf.foreachWithName
import dimwit.tensortree.TreeOf.ops.*
import witdraw.*
import witdraw.inference.{Latent, NUTS}

/** A [[Model]] built from models: a location-scale regression for two
  * outcomes, e.g. blood pressure and cholesterol, measured on the same
  * patients.
  *
  * Each outcome has a mean and a scale that both depend on the features, the
  * scale through a log link:
  * {{{
  * y_n ~ Normal(a + x_n · b,  exp(c + x_n · d))
  * }}}
  *
  * The parts are models too, written as modules: a trait that extends
  * [[Part]] declares a part, and each object that extends it, and `Model`, is
  * one instance of it.
  *   - [[Linear]]: an intercept and weights, `intercept + x · weights`.
  *   - [[Outcome]]: two `Linear`s, one for the mean and one for the log-scale,
  *     and the outcome itself.
  *
  * The model, [[locationScale]], has two `Outcome`s, so four `Linear`s. Each
  * instance has its own sites, named by its path, e.g.
  * `locationScale.bloodPressure.scale.Weights`.
  *
  * Each part also returns a typed record of its values, e.g.
  * [[Linear.Values]], which nest like the parts do, so the model's result
  * holds the record of the whole model: in a forward run and in every
  * posterior sample alike. The records are for reading. Values for sites are
  * written with `:=`, and the model turns them into a record by running
  * forward, never the other way round.
  */
object LocationScale:

  trait Patient derives Label // one entry per patient
  trait Feature derives Label // one entry per feature, e.g. age and weight

  /** `intercept + x · weights`, with normal priors of scale `priorScale`. */
  trait Linear(priorScale: Float) extends Part:
    object Intercept extends Site[Tensor0[Float32]]
    object Weights extends Site[Tensor1[Feature, Float32]]

    /** `intercept + x · weights`, and the values of the intercept and weights. */
    def apply(x: Tensor2[Patient, Feature, Float32])(using ProbContext) =
      val nFeatures = x.shape(Axis[Feature])
      val intercept = Intercept ~ Normal(0f, priorScale)
      val weights = Weights ~ Normal.isotropic(
        Tensor1(Axis[Feature] -> nFeatures).fill(0f),
        priorScale
      )
      (
        output = x.dot(Axis[Feature])(weights) +! intercept,
        values = Linear.Values(intercept, weights)
      )

  object Linear:
    case class Values(
        intercept: Tensor0[Float32],
        weights: Tensor1[Feature, Float32]
    )

  /** One outcome: its mean and log-scale are linear in the features. The
    * log-scale has tighter priors, as it acts through `exp`.
    */
  trait Outcome extends Part:
    object mean extends Linear(priorScale = 1f), Model
    object scale extends Linear(priorScale = 0.5f), Model
    object Y extends Site[Tensor1[Patient, Float32]]

    /** The outcome, and the values of its mean and scale. */
    def apply(x: Tensor2[Patient, Feature, Float32])(using ProbContext) =
      val m = mean(x)
      val s = scale(x)
      val y = Y ~ Normal(m.output, s.output.exp)
      (y = y, values = Outcome.Values(m.values, s.values))

  object Outcome:
    case class Values(mean: Linear.Values, scale: Linear.Values)

  /** The model: two outcomes measured on the same patients. */
  object locationScale extends Model:
    object bloodPressure extends Outcome, Model
    object cholesterol extends Outcome, Model

    /** The values of all parameters of the model. */
    case class Values(bloodPressure: Outcome.Values, cholesterol: Outcome.Values)

    /** The two outcomes, and the values of all parameters. */
    def apply(x: Tensor2[Patient, Feature, Float32])(using ProbContext) =
      val bp = bloodPressure(x)
      val ch = cholesterol(x)
      (bloodPressure = bp.y, cholesterol = ch.y, values = Values(bp.values, ch.values))

  // -- runnable example -------------------------------------------------

  @main
  def locationScaleExample(): Unit =
    import locationScale.{bloodPressure as bp, cholesterol as ch}
    dimwit.initialize()

    // ---- simulated data -----------------------------------------------
    val nPatients = 300
    val (kx, ky) = Key(0L).split2()
    val x = Normal
      .isotropic(Tensor2(Axis[Patient] -> nPatients, Axis[Feature] -> 2).fill(0f), 1f)
      .sample(kx)

    // The true values, as values for the sites. Observing them and running
    // the model forward draws the outcomes, and gives the true values as the
    // model's typed record.
    def weights(w: Float*) = Tensor1(Axis[Feature]).fromArray(w.toArray)
    val truth = Seq(
      bp.mean.Intercept := Tensor0(1.0f),
      bp.mean.Weights := weights(0.8f, -0.5f),
      bp.scale.Intercept := Tensor0(-0.7f),
      bp.scale.Weights := weights(0.4f, 0.0f),
      ch.mean.Intercept := Tensor0(-1.0f),
      ch.mean.Weights := weights(0.0f, 1.2f),
      ch.scale.Intercept := Tensor0(0.0f),
      ch.scale.Weights := weights(0.0f, -0.3f)
    )
    val simulated = ForwardSampler.run(ky)(observe(truth*)(locationScale(x)))

    // ---- inference ----------------------------------------------------
    // All parameters can take any real value: the scales are positive
    // through the log link.
    val latent = Latent.discover:
      observe(bp.Y := simulated.bloodPressure, ch.Y := simulated.cholesterol):
        locationScale(x)

    println("latent sites:")
    latent.sites.foreach(s => println(s"  ${s.name}"))

    // Start every unconstrained value at 0, i.e. mean 0 and scale 1 for every
    // patient, rather than at a random prior draw, which can have extreme
    // scales.
    val (startKey, warmupKey, sampleKey) =
      val ks = Key(1L).split(3)
      (ks(0), ks(1), ks(2))
    val start = latent.initRandom(startKey, radius = 0f)

    // The warmup tunes the step size and the mass matrix.
    val adapted = NUTS.adapt(latent, warmupKey, start, numSteps = 500)
    println(f"NUTS adapted step size: ${adapted.stepSize}%.3f")
    val chain = adapted.sample(sampleKey, 1000)
    println(f"NUTS divergences: ${chain.numDivergent} / ${chain.size}")

    // ---- posterior ----------------------------------------------------
    // Each draw's values as a typed record, from the model's result, and
    // their mean, computed on the whole tree.
    val draws = chain.samples.map(_.values)
    val posteriorMean = Tensor0(1f / draws.size) **! draws.reduce(_ ++ _)
    println(
      f"bloodPressure.scale.weights: ${posteriorMean.bloodPressure.scale.weights}"
    )

    println("\nposterior mean (true value)")
    def leaves(v: locationScale.Values): List[(String, String)] =
      val out = List.newBuilder[(String, String)]
      v.foreachWithName([T <: Tuple] =>
        (_: Labels[T]) ?=>
          (name: String, t: Tensor[T, Float32]) => out += name -> t.toString
      )
      out.result()
    for ((name, mean), (_, trueValue)) <- leaves(posteriorMean).zip(leaves(simulated.values)) do
      println(f"  $name%-32s $mean   ($trueValue)")
