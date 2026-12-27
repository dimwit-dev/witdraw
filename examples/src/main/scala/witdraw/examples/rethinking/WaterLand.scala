package witdraw
package examples.rethinking

import dimwit.*
import dimwit.stats.*

import witdraw.*
import witdraw.inference.NUTS
import witdraw.plots.TracePlot.tracePlot

import witdraw.examples.Plots.{histogramPlot, plotGrid}
import io.github.quafadas.plots.SetupVegaBrowser.{*, given}
import scala.concurrent.{Future, blocking}
import scala.concurrent.ExecutionContext.Implicits.global
import scala.concurrent.Await
import scala.concurrent.duration.Duration
import witdraw.inference.NUTSAdaptation
import witdraw.ProbContext

object WaterLandExample:

  /** Tossing a globe `numTosses` times: the proportion of water on its
    * surface, and how often it lands on water.
    */
  object globeTossing extends Model:
    object WaterProp extends Site[Tensor0[Float32]]
    object WaterCount extends Site[Tensor0[Int32]]

    def apply(numTosses: Int)(using ProbContext) =
      val wp = WaterProp ~ Uniform(0f, 1f)
      val wc = WaterCount ~ Binomial(numTosses, Prob(wp))
      (waterProp = wp, waterCount = wc)

  @main
  def runWaterLand(): Unit =
    import globeTossing.{WaterCount, WaterProp}
    dimwit.initialize()
    val numTosses = 9
    val waterCountData = Tensor0(6)

    // one key for each random step, so that they do not share randomness
    val Seq(priorKey, warmupKey, sampleKey, predictiveKey) = Key(42).split(4)

    val samples = ForwardSampler.sample(priorKey, 1000):
      globeTossing(numTosses)

    // stacked field by field along Draw: each a Tensor1[Draw, ...]
    val prior = samples.stacked

    def conditioned(using ProbContext) =
      observe(WaterCount := waterCountData)(globeTossing(numTosses))

    val latent = Latent.discover(conditioned)
    println(s"Latent sites: ${latent.sites.map(_.name).mkString(", ")}")

    val numWarmup = 500
    val nSamples = 2000

    // The warmup tunes the step size and the mass matrix.
    val adapted =
      NUTS.adapt(latent, warmupKey, latent.init, numSteps = numWarmup)

    println(f"NUTS adapted step size: ${adapted.stepSize}%.3f")
    val runs =
      for key <- sampleKey.split(4)
      yield Future(blocking(adapted.sample(key, nSamples)))
    val chains = Await.result(Future.sequence(runs), Duration.Inf)

    // the model's result at each draw of all chains, as for the prior samples
    val posterior = chains.flatMap(_.samples).stacked

    // Posterior predictive check: the model run forward, with the parameters
    // of each posterior draw
    val posteriorPredictive = predictiveKey
      .split(chains.size)
      .zip(chains)
      .flatMap((key, chain) =>
        ForwardSampler.sample(key, chain.samples): s =>
          observe(WaterProp := s.waterProp)(globeTossing(numTosses))
      )
      .stacked

    def histogram(values: Tensor1[Draw, Float32], title: String) =
      histogramPlot(values).overlay(_.title := title)
    plotGrid(columns = 1)(
      plotGrid(columns = 4)(
        histogram(prior.waterProp, "prior samples"),
        histogram(prior.waterCount.asFloat32, "prior predictive samples"),
        histogram(posterior.waterProp, "posterior samples"),
        histogram(
          posteriorPredictive.waterCount.asFloat32,
          s"posterior predictive samples (observed: ${waterCountData.item})"
        )
      ),
      tracePlot(chains)(s => (waterProp = s.waterProp))
    ).plot()
    println("check your browser to see the plot")
