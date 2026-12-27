package witdraw.plots

import io.github.quafadas.plots.SetupVega.{*, given}

import dimwit.*
import dimwit.tensor.Labels

import dimwit.tensortree.{TensorTree, TreeOf}

import witdraw.{AxisNames, FieldNames}
import witdraw.inference.{Draws, ModelResult}

/** Forest plots of MCMC chains, in the style of ArviZ's `plot_forest`: one row
  * per element of each quantity, with a point estimate and nested credible
  * intervals, the narrowest drawn thickest.
  *
  * It takes the chains of a sampler, and picks the quantities to show from the
  * model's result at each draw, as a named tuple; its fields name the rows:
  * {{{
  * forestPlot(chains, Axis[Predictor].names(predictorNames))(
  *   s => (sigma = s.sigma, beta = s.beta)
  * ).plot()
  * }}}
  * By default the chains are pooled into one row per element, as with
  * `combined=True` in ArviZ, with 50% and 95% equal-tailed intervals around
  * the mean; [[Options]] changes that, e.g. one row per chain, in its own
  * color:
  * {{{
  * forestPlot(chains)(s => (sigma = s.sigma), Options(combined = false, ciProbs = Seq(0.8, 0.95))).plot()
  * }}}
  */
object ForestPlot:

  val spec = VegaPlot.fromResource("witdraw/plots/forest.vl.json")

  /** The point drawn on each row. */
  enum PointEstimate:
    case Mean, Median

  /** The kind of the credible intervals: equal-tailed, between the quantiles
    * `(1 - p) / 2` and `(1 + p) / 2`, or the highest density interval, the
    * narrowest one holding a fraction `p` of the draws.
    */
  enum Interval:
    case ETI, HDI

  /** How to draw a forest plot.
    *
    * @param combined
    *   whether to pool the chains into one row per element, or show one row
    *   per chain
    * @param ciProbs
    *   the probabilities of the credible intervals; the narrowest is drawn
    *   thickest
    * @param pointEstimate
    *   the point drawn on each row
    * @param interval
    *   the kind of the credible intervals
    * @param width
    *   the width of the plot, in pixels
    */
  final case class Options(
      combined: Boolean = true,
      ciProbs: Seq[Double] = Seq(0.5, 0.95),
      pointEstimate: PointEstimate = PointEstimate.Mean,
      interval: Interval = Interval.ETI,
      width: Int = 500
  ):
    require(ciProbs.nonEmpty, "no credible interval probabilities given")
    require(
      ciProbs.forall(p => p > 0 && p < 1),
      s"credible interval probabilities must be between 0 and 1, but are ${ciProbs.mkString(", ")}"
    )

  /** The forest plot of the fields of `select`, from the chains of a sampler,
    * all of the same length, drawn as set in `options`.
    *
    * @param axisNames
    *   names for the entries along some axes, used in the row labels, e.g.
    *   `Axis[Predictor].names(predictorNames)`; by default the entries are
    *   numbered, `beta[0]`, `beta[1]`, ...
    * @param select
    *   the quantities to show, from the model's result at a draw
    */
  def forestPlot[P, I, A, R](
      chains: Seq[witdraw.inference.Chain[P, I]],
      axisNames: AxisNames[?]*
  )(using ModelResult[P, A])(select: A => R, options: Options = Options())(using
      TensorTree[R],
      TreeOf[R, Float32],
      FieldNames[R]
  ) =
    build(Draws.ofRecords(chains.map(_.samples.map(select)), axisNames), options)

  private def build(quantities: Seq[Draws[?]], options: Options) =
    import options.*
    val probs = ciProbs.distinct.sorted(using Ordering[Double].reverse)

    // One group of draws per row: label, chain, draws.
    val groups = quantities.flatMap: draws =>
      val perDraw = draws.values
      draws.elementNames.zipWithIndex.flatMap: (label, e) =>
        val perChain = perDraw.map(_.map(_(e)).toArray)
        if combined then Seq((label, "all", perChain.flatten.toArray))
        else perChain.zipWithIndex.map((xs, c) => (label, s"chain $c", xs))
    val labels = groups.map(_._1).distinct

    val rows = groups.map: (label, chain, xs) =>
      val sorted = xs.sorted
      val estimate = pointEstimate match
        case PointEstimate.Mean   => sorted.sum / sorted.length
        case PointEstimate.Median => Draws.quantile(sorted, 0.5)
      val intervals = probs.map: p =>
        interval match
          case Interval.ETI => (Draws.quantile(sorted, (1 - p) / 2), Draws.quantile(sorted, (1 + p) / 2))
          case Interval.HDI => Draws.hdi(sorted, p)
      (label, chain, estimate, intervals)

    // the widest interval first, the thinnest line
    val intervalData =
      for
        (p, i) <- probs.zipWithIndex
        (label, chain, _, intervals) <- rows
      yield
        val (lo, hi) = intervals(i)
        (label = label, chain = chain, interval = f"${p * 100}%.0f%%", lo = lo, hi = hi, strokeWidth = 1.5 + 2.5 * i)
    val pointData = rows.map: (label, chain, estimate, _) =>
      (label = label, chain = chain, estimate = estimate)

    val step = if combined then 22 else math.max(22, 10 * quantities.head.chains.size)
    val plot = spec.overlay(
      _.width := width,
      _.height.step := step,
      _.encoding.y.sort := labels,
      _.layer._0.data.values := intervalData,
      _.layer._1.data.values := pointData,
      _.layer._1.encoding.tooltip._2.title := pointEstimate.toString
    )
    // pooled, there is only one color, which needs no legend
    if combined then plot.overlay(_.encoding.color.legend := Json.Null) else plot
