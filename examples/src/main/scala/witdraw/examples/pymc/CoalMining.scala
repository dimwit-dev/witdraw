package witdraw
package examples.pymc

import dimwit.*
import dimwit.stats.{DiscreteUniform, Exponential, Poisson}

import witdraw.*
import witdraw.inference.{Latent, NUTS}

import scala.concurrent.{Await, Future, blocking}
import scala.concurrent.ExecutionContext.Implicits.global
import scala.concurrent.duration.Duration

import io.github.quafadas.plots.SetupVegaBrowser.{*, given}
import witdraw.plots.TracePlot.tracePlot
import witdraw.inference.Summary.summary
import witdraw.marginal.{marginalize, sampleLast}

/** The coal mining disasters switchpoint model, after the PyMC example "Coal
  * mining disasters": the yearly number of disasters in the UK from 1851 to
  * 1961 is Poisson, with one rate up to an unknown switchpoint year and another
  * one after it.
  *
  * The model is the same as in PyMC; inference differs. PyMC samples the
  * discrete switchpoint with a Metropolis step. Here, `marginalize` sums it
  * out, which is exact as it takes only 111 values, and inference uses
  * `p(rates, switchpoint | data) = p(rates | data) p(switchpoint | rates, data)`:
  * NUTS samples `p(rates | data)`, and `sampleLast` then draws a switchpoint
  * from `p(switchpoint | rates, data)` for every draw, which is exact too.
  */
object CoalMining:

  private val disastersSpec = VegaPlot.fromResource("witdraw/examples/disasters.vl.json")
  private val switchpointSpec = VegaPlot.fromResource("witdraw/examples/switchpoint.vl.json")

  trait Year derives Label // one entry per year with an observed count

  /** The switchpoint model: a disaster rate that drops at an unknown year. */
  object coalMining extends Model:
    object SwitchPoint extends Site[Tensor0[Int32]]
    object EarlyRate extends Site[Tensor0[Float32]]
    object LateRate extends Site[Tensor0[Float32]]
    object Disasters extends Site[Tensor1[Year, Int32]]

    def apply(years: Tensor1[Year, Int32])(using ProbContext) =
      // the upper bound is exclusive: the switchpoint is one of 1851 to 1961
      val switchpoint = SwitchPoint ~ DiscreteUniform(1851, 1962)
      val earlyRate = EarlyRate ~ Exponential(1f)
      val lateRate = LateRate ~ Exponential(1f)
      val rate = where_!(switchpoint >=! years, earlyRate, lateRate)
      val disasters = Disasters ~ Poisson(rate)
      (
        switchpoint = switchpoint,
        earlyRate = earlyRate,
        lateRate = lateRate,
        rate = rate,
        disasters = disasters
      )

  @main
  def runCoalMining(): Unit =
    import coalMining.{Disasters, SwitchPoint}
    dimwit.initialize()

    // format: off
    val disaster_data = Seq(
        4, 5, 4, 0, 1, 4, 3, 4, 0, 6, 3, 3, 4, 0, 2, 6,
        3, 3, 5, 4, 5, 3, 1, 4, 4, 1, 5, 5, 3, 4, 2, 5,
        2, 2, 3, 4, 2, 1, 3, Float.NaN, 2, 1, 1, 1, 1, 3, 0, 0,
        1, 0, 1, 1, 0, 0, 3, 1, 0, 3, 2, 2, 0, 1, 1, 1,
        0, 1, 0, 1, 0, 0, 0, 2, 1, 0, 0, 0, 1, 1, 0, 2,
        3, 3, 1, Float.NaN, 2, 1, 1, 1, 1, 2, 4, 2, 0, 0, 1, 4,
        0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 1, 0, 1
    )
    // format: on
    val years = Seq.range(1851, 1962)
    val df =
      for (numDisasters, year) <- disaster_data.zip(years).toVector
      yield (
        numDisasters =
          if numDisasters.isNaN() then None else Some(numDisasters),
        year = year
      )

    disastersSpec.plot(
      _.data.values := df.map(d =>
        (
          year = d.year,
          disasters = d.numDisasters.getOrElse(0f),
          status =
            if d.numDisasters.isEmpty then "missing (NaN)" else "observed"
        )
      )
    )

    // PyMC imputes the two missing counts; here they are left out. The
    // switchpoint may still be any year.
    val observed = df.collect { case (numDisasters = Some(n), year = y) =>
      (n.toInt, y)
    }
    val observedYears =
      Tensor1(Axis[Year]).fromArray(observed.map(_._2).toArray)
    val counts = Tensor1(Axis[Year]).fromArray(observed.map(_._1).toArray)

    // NUTS on p(rates | data), with the switchpoint summed out
    def observedModel(using ProbContext) =
      observe(Disasters := counts)(coalMining(observedYears))
    val posterior = Latent.discover(marginalize(SwitchPoint)(observedModel))
    println(s"latent sites: ${posterior.sites.map(_.name).mkString(", ")}")

    val numChains = 4
    val numDraws = 1000
    val Seq(initKey, chainsKey) = Random.Key(42).split(2)
    val starts = initKey.split(numChains).map(posterior.initRandom(_))
    def chain(key: Random.Key, start: posterior.Params) =
      val (warmupKey, sampleKey) = key.split2()
      val adapted = NUTS.adapt(posterior, warmupKey, start, numSteps = 1000)
      adapted.sample(sampleKey, numDraws)

    val runs = chainsKey
      .split(numChains)
      .zip(starts)
      .map((key, start) => Future(blocking(chain(key, start))))
    val chains = Await.result(Future.sequence(runs), Duration.Inf)
    println(
      s"NUTS divergences: ${chains.map(_.numDivergent).sum} / ${numChains * numDraws}"
    )

    // the model's results, with a switchpoint drawn from
    // p(switchpoint | rates, data) for every draw
    val withSwitchpoint = posterior.resultOf(sampleLast(SwitchPoint)(observedModel))
    tracePlot(chains)(using withSwitchpoint)(s =>
      (
        switchpoint = s.switchpoint.asFloat32,
        earlyRate = s.earlyRate,
        lateRate = s.lateRate
      )
    ).plot()
    println(
      summary(chains)(using withSwitchpoint)(s =>
        (
          switchpoint = s.switchpoint.asFloat32,
          earlyRate = s.earlyRate,
          lateRate = s.lateRate
        )
      )
    )

    // the posterior of the switchpoint: the frequencies of its draws
    val drawn = chains.flatMap(_.samples(using withSwitchpoint).map(_.switchpoint.item))
    val switchpointPosterior = years.map(y => drawn.count(_ == y).toFloat / drawn.size)
    println("most likely switchpoints (last year of the early rate):")
    for (year, p) <- years.zip(switchpointPosterior).sortBy(-_._2).take(5)
    do println(f"  $year: $p%.3f")
    switchpointSpec.plot(
      _.data.values := years.zip(switchpointPosterior).map((year, p) => (year = year, probability = p))
    )
