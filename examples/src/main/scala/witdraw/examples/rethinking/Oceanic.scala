package witdraw.examples.rethinking

import dimwit.*
import dimwit.stats.*
import witdraw.*
import io.github.quafadas.table.*
import scala.NamedTuple.{Names, DropNames}
import witdraw.inference.{Latent, NUTS}
import witdraw.examples.Plots.{histogramPlot, plotGrid}
import io.github.quafadas.plots.SetupVegaBrowser.{*, given}

object OceanicExample:

  trait Society derives Label

  /** The number of tools of each society: a Poisson regression on the log
    * population, with society intercepts correlated by distance (a Gaussian
    * process).
    */
  object tools extends Model:
    object NumTools extends Site[Tensor1[Society, Int32]]
    object SocietyIntercept extends Site[Tensor1[Society, Float32]]
    object GlobalIntercept extends Site[Tensor0[Float32]]
    object SocietySlope extends Site[Tensor0[Float32]]
    object Eta2 extends Site[Tensor0[Float32]]
    object Rho2 extends Site[Tensor0[Float32]]

    def apply(
        population: Tensor1[Society, Float32],
        distances: Tensor2[Society, Prime[Society], Float32]
    )(using ProbContext) =
      val numSocieties = 10
      val globalIntercept =
        GlobalIntercept ~ Normal(Tensor0(0.0f), Tensor0(10.0f))

      val eta2: Tensor0[Float32] =
        Eta2 ~ HalfCauchy(Tensor0(0.0f), Tensor0(1.0f))

      val rho2: Tensor0[Float32] =
        Rho2 ~ HalfCauchy(Tensor0(0.0f), Tensor0(1.0f))

      val squaredists = distances * distances
      val K: Tensor2[Society, Prime[Society], Float32] =
        eta2 *! (-rho2 *! squaredists).exp + Tensor2(
          Axis[Society] -> numSocieties
        ).eye *! Tensor0(0.01f)

      val societyIntercept = SocietyIntercept ~ MVNormal(
        mean = Tensor1(Axis[Society] -> numSocieties).fill(0f),
        covariance = K
      )

      val societySlope = SocietySlope ~ Normal(Tensor0(0f), Tensor0(1f))

      val logToolRate =
        globalIntercept +! societyIntercept + societySlope *! population.log
      val toolRate = logToolRate.exp

      val numTools = NumTools ~ Poisson(toolRate)

      (
        globalIntercept = globalIntercept,
        societyIntercept = societyIntercept,
        societySlope = societySlope,
        eta2 = eta2,
        rho2 = rho2,
        numTools = numTools
      )

  @main
  def runOceanicExample(): Unit =
    import tools.NumTools
    dimwit.initialize()

    // Pairwise distances between the 10 societies; the first, unnamed column holds the island names
    type Islands = (
        "Malekula",
        "Tikopia",
        "Santa_Cruz",
        "Yap",
        "Lau_Fiji",
        "Trobriand",
        "Chuuk",
        "Manus",
        "Tonga",
        "Hawaii"
    )
    val distMatrix = CSV
      .fromTyped["" *: Islands, String *: Tuple.Map[Islands, [_] =>> Double]](
        os.pwd / "data" / "islandsDistMatrix.csv"
      )
      .toVector
    val distances = Tensor2(Axis[Society] -> 10, Axis[Prime[Society]] -> 10)
      .fromArray(
        distMatrix.toArray.flatMap(row =>
          row.toTuple.drop(1).toList.asInstanceOf[List[Double]].map(_.toFloat)
        )
      )

    type Kline = (
        culture: String,
        population: Int,
        contact: String,
        total_tools: Int,
        mean_TU: Double,
        lat: Double,
        lon: Double,
        lon2: Double,
        logpop: Double
    )

    val kline2 = CSV
      .fromTyped[Names[Kline], DropNames[Kline]](
        os.pwd / "data" / "Kline2.csv"
      )
      .toVector
      .toColumnOriented

    val population = Tensor1(Axis[Society] -> 10)
      .fromArray(kline2.population.toArray.map(_.toFloat))
    val numTools = Tensor1(Axis[Society]).fromArray(kline2.total_tools.toArray)

    // eta2 and rho2 are the scale and decay rate of the covariance kernel,
    // so both have HalfCauchy priors, and Latent samples them on the log scale.
    val posterior = Latent.discover:
      observe(NumTools := numTools)(tools(population, distances))
    println(s"latent sites: ${posterior.sites.map(_.name).mkString(", ")}")

    val numWarmup = 200
    val nSamples = 500
    // The warmup tunes the step size and the mass matrix.
    val (warmupKey, sampleKey) = Key(42).split2()
    val adapted =
      NUTS.adapt(posterior, warmupKey, posterior.init, numSteps = numWarmup)
    println(f"NUTS adapted step size: ${adapted.stepSize}%.3f")
    val chain = adapted.sample(sampleKey, nSamples)
    // the model's results at all draws, stacked field by field along Draw
    val samples = chain.samples.stacked

    println(s"NUTS divergences: ${chain.numDivergent} / $nSamples")
    for (name, draws) <- List(
        "globalIntercept" -> samples.globalIntercept,
        "societySlope" -> samples.societySlope,
        "eta2" -> samples.eta2,
        "rho2" -> samples.rho2
      )
    do
      println(
        f"$name%-16s mean ${draws.mean.item}%7.3f  sd ${draws.std.item}%6.3f"
      )
    val p1 = histogramPlot(samples.globalIntercept)
      .overlay(_.title := "Posterior of globalIntercept")

    val p2 = histogramPlot(samples.societySlope)
      .overlay(_.title := "Posterior of societySlope")

    val p3 = histogramPlot(samples.societyIntercept.select(Axis[Society].at(0)))
      .overlay(_.title := "Posterior of societyIntercept 0")

    val p4 = histogramPlot(samples.societyIntercept.select(Axis[Society].at(1)))
      .overlay(_.title := "Posterior of societyIntercept 1")

    plotGrid(columns = 2)(p1, p2, p3, p4).plot()
