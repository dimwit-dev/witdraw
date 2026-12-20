package witdraw.plots

import io.github.quafadas.plots.SetupVega.{*, given}

import dimwit.*
import dimwit.tensor.Labels

import dimwit.tensortree.{TensorTree, TreeOf}

import witdraw.{AxisNames, FieldNames, ModelResult}
import witdraw.inference.{Diagnostics, Draws, SamplerInfo}

/** Trace plots of MCMC chains, in the style of ArviZ's `plot_trace`: for each
  * element of a quantity, one row with the density of every chain on the left
  * and the draws of every chain on the right, with R-hat and the effective
  * sample size in the row's title.
  *
  * It takes the chains of a sampler, and picks the quantities to show from the
  * model's result at each draw, as a named tuple; its fields name the rows:
  * {{{
  * tracePlot(chains)(s => (sigma = s.sigma, tau = s.tau)).plot()
  * // with names for the entries along an axis: beta[male], beta[siblings], ...
  * tracePlot(chains, Axis[Predictor].names(predictorNames))(s => (beta = s.beta)).plot()
  * }}}
  * The divergent transitions of NUTS are marked on the traces.
  */
object TracePlot:

  /** One row: the densities of the chains, and their traces with the
    * divergences on top.
    */
  val rowSpec = VegaPlot.fromResource("witdraw/plots/trace.vl.json")

  /** The trace plots of the fields of `select`, one below the other, from the
    * chains of a sampler, all of the same length. Divergent transitions are
    * marked on the traces.
    *
    * @param axisNames
    *   names for the entries along some axes, e.g.
    *   `Axis[Predictor].names(predictorNames)`; by default the entries are
    *   numbered, `beta[0]`, `beta[1]`, ...
    * @param select
    *   the quantities to show, from the model's result at a draw
    */
  def tracePlot[P, I, A, R](
      chains: Seq[witdraw.inference.Chain[P, I]],
      axisNames: AxisNames[?]*
  )(using ModelResult[P, A], SamplerInfo[I])(select: A => R)(using
      TensorTree[R],
      TreeOf[R, Float32],
      FieldNames[R]
  ) =
    val records = chains.map(_.samples.map(select))
    val divergent = chains.map(_.divergent)
    concatPlot(columns = 1)(Draws.ofRecords(records, axisNames).flatMap(rows(_, divergent))*)

  /** One row per element of the quantity. */
  private def rows[T <: Tuple](
      draws: Draws[T],
      divergent: Seq[Seq[Boolean]]
  ): Seq[VegaSpec[?]] =
    import draws.{chains, numDraws, numElements}
    given Labels[T] = draws.labels
    require(
      divergent.isEmpty || (divergent.size == chains.size && divergent.forall(_.size == numDraws)),
      "divergent must have one flag per draw of each chain"
    )

    // values(c)(d)(e): chain c, draw d, element e
    val values = draws.values
    val names = draws.elementNames

    val (rhat, ess) =
      if numDraws >= 4 then
        (Some(flat(Diagnostics.rhat(draws.stacked))), Some(flat(Diagnostics.ess(draws.stacked))))
      else (None, None)

    val divergentDraws =
      divergent.flatMap(_.zipWithIndex.collect { case (true, d) => d }).distinct

    (0 until numElements).map: e =>
      val title = (rhat, ess) match
        case (Some(r), Some(n)) => f"${names(e)}   R-hat ${r(e)}%.3f · ESS ${n(e)}%.0f"
        case _                  => names(e)
      val points =
        for
          (chain, c) <- values.zipWithIndex
          (draw, d) <- chain.zipWithIndex
        yield (chain = s"chain $c", draw = d, value = draw(e))
      rowSpec.overlay(
        _.title := title,
        _.data.values := points,
        _.hconcat._1.layer._1.data.values := divergentDraws.map(d => (draw = d))
      )

  private def flat[T <: Tuple: Labels](t: Tensor[T, Float32]): Array[Double] =
    Draws.flat(t)
