package witdraw.examples.rethinking

import dimwit.*
import dimwit.stats.Bernoulli
import dimwit.stats.Exponential
import dimwit.stats.Normal
import dimwit.stats.Uniform
import witdraw.Latent
import witdraw.stacked
import witdraw.ProbContext
import witdraw.Site
import witdraw.Model
import witdraw.observe
import witdraw.inference.NUTS
import witdraw.examples.Plots.{histogramPlot, plotGrid}
import io.github.quafadas.plots.SetupVegaBrowser.{*, given}
import io.github.quafadas.table.*
import scala.NamedTuple.{Names, DropNames}

object Chimpanzees:

  trait Trial derives Label // Each row is one experimental trial
  trait Chimp derives Label // The 7 individual chimpanzee subjects

  /** The chimpanzees' choices: varying intercepts per chimp, and the effects
    * of the prosocial option and of a partner.
    */
  object prosociality extends Model:
    object PulledLeft extends Site[Tensor1[Trial, Bool]]

    // Per-chimp baseline log-odds of pulling left (partial pooling via hierarchical prior)
    object ChimpIntercept extends Site[Tensor1[Chimp, Float32]]
    // Population-level mean log-odds (the grand intercept)
    object PopulationIntercept extends Site[Tensor0[Float32]]
    // Effect of the prosocial option being on the left
    object ProsocialEffect extends Site[Tensor0[Float32]]
    // Additional effect when a partner is present (interaction term)
    object PartnerEffect extends Site[Tensor0[Float32]]
    // Between-chimp standard deviation (controls partial pooling strength)
    object ChimpVariability extends Site[Tensor0[Float32]]

    /** The choices in all trials: `hasPartner` and `prosocialOnLeft` are 1
      * or 0 per trial, and `chimpIndex` the chimp of each, out of `nChimps`.
      */
    def apply(
        hasPartner: Tensor1[Trial, Int32],
        prosocialOnLeft: Tensor1[Trial, Int32],
        chimpIndex: Seq[Int],
        nChimps: Int
    )(using ProbContext) =
      // How much extra pull-left tendency when a partner is present
      val partnerEffect = PartnerEffect ~ Normal(Tensor0(0f), Tensor0(10f))

      // Between-chimp spread — smaller = more pooling toward population mean
      val chimpVariability = ChimpVariability ~ Exponential(Tensor0(1f))

      // Per-chimp intercepts drawn from a common population distribution
      val chimpIntercept = ChimpIntercept ~ Normal(
        Tensor1(Axis[Chimp] -> nChimps).fill(0f),
        Tensor1(Axis[Chimp] -> nChimps).fill(1f) *! chimpVariability
      )

      // Shared baseline across all chimps
      val populationIntercept =
        PopulationIntercept ~ Normal(Tensor0(0f), Tensor0(10f))
      // Look up each trial's chimp intercept
      val chimpBaselinePerTrial: Tensor1[Trial, Float32] =
        chimpIntercept
          .relabelTo(Axis[Trial])
          .select(Axis[Trial].at(chimpIndex))

      // Effect of the prosocial option's side
      val prosocialEffect = ProsocialEffect ~ Normal(Tensor0(0f), Tensor0(10f))

      // Partner modulation: partnerEffect is only active when a partner is present
      val partnerModulation = partnerEffect *! hasPartner.asFloat32
      // Log-odds → probability of pulling left
      val probPullLeft = Prob(
        Tensor.sigmoid(
          populationIntercept +! chimpBaselinePerTrial +
            ((prosocialEffect +! partnerModulation) * prosocialOnLeft.asFloat32)
        )
      )
      val pulledLeft = PulledLeft ~ Bernoulli(probPullLeft)
      (
        chimpIntercept = chimpIntercept,
        populationIntercept = populationIntercept,
        prosocialEffect = prosocialEffect,
        partnerEffect = partnerEffect,
        chimpVariability = chimpVariability,
        pulledLeft = pulledLeft
      )

  @main
  def chimps(): Unit =
    import prosociality.PulledLeft
    dimwit.initialize()

    type Chimps = (
        actor: Int,
        recipient: String,
        condition: Int,
        block: Int,
        trial: Int,
        prosoc_left: Int,
        chose_prosoc: Int,
        pulled_left: Int
    )

    val df = CSV
      .fromTyped[Names[Chimps], DropNames[Chimps]](
        os.pwd / "data" / "chimpanzees.csv"
      )
      .toVector
      .toColumnOriented

    // Whether a partner chimp was present in this trial (the "condition")
    val hasPartner =
      Tensor1(Axis[Trial]).fromArray(df.condition.toArray)
    // Whether the prosocial food option was on the left side
    val prosocialOnLeft =
      Tensor1(Axis[Trial]).fromArray(df.prosoc_left.toArray)
    // Observed outcome: did the chimp pull the left lever?
    val pulledLeft =
      Tensor1(Axis[Trial]).fromArray(
        df.pulled_left.toArray.map(b => if b == 1 then true else false)
      )
    val chimps = df.actor.toSet.toList.sorted

    // For each trial, the index of the chimp that performed it
    val chimpIndexPerTrial = df.actor.map(actor => chimps.indexOf(actor))

    val nTrials = hasPartner.shape(Axis[Trial])
    val nChimps = df.actor.toSet.size

    // The between-chimp spread has an Exponential prior, so Latent samples it
    // on the log scale.
    val posterior =
      Latent.discover:
        observe(PulledLeft := pulledLeft):
          prosociality(hasPartner, prosocialOnLeft, chimpIndexPerTrial, nChimps)
    println(s"latent sites: ${posterior.sites.map(_.name).mkString(", ")}")

    val numWarmup = 2000
    val nSamples = 5000
    // The warmup tunes the step size and the mass matrix.
    val (warmupKey, sampleKey) = Key(42).split2()
    val adapted =
      NUTS.adapt(posterior, warmupKey, posterior.init, numSteps = numWarmup)
    println(f"NUTS adapted step size: ${adapted.stepSize}%.3f")
    val chain = adapted.sample(sampleKey, nSamples)
    println(s"NUTS divergences: ${chain.numDivergent} / $nSamples")
    // the model's results at all draws, stacked field by field along Draw
    val samples = chain.samples.stacked
    for (name, draws) <- List(
        "populationIntercept" -> samples.populationIntercept,
        "prosocialEffect" -> samples.prosocialEffect,
        "partnerEffect" -> samples.partnerEffect,
        "chimpVariability" -> samples.chimpVariability
      )
    do
      println(
        f"$name%-20s mean ${draws.mean.item}%7.3f  sd ${draws.std.item}%6.3f"
      )

    // val pChimpIntercept =
    //   Plotting.plotHistogram(
    //     samples.chimpIntercept,
    //     title = Some("Posterior of chimpIntercept")
    //   )
    val pProsocialEffect =
      histogramPlot(samples.prosocialEffect)
      .overlay(_.title := "Posterior of prosocialEffect")
    val pPartnerEffect =
      histogramPlot(samples.partnerEffect)
      .overlay(_.title := "Posterior of partnerEffect")

    val chimp0Plot = histogramPlot(samples.chimpIntercept.select(Axis[Chimp].at(0)))
      .overlay(_.title := "Posterior of chimpIntercept[0]")
    val chimp1Plot = histogramPlot(samples.chimpIntercept.select(Axis[Chimp].at(1)))
      .overlay(_.title := "Posterior of chimpIntercept[1]")
    plotGrid(columns = 2)(
      chimp0Plot,
      pProsocialEffect,
      pPartnerEffect,
      chimp1Plot
    ).plot()
