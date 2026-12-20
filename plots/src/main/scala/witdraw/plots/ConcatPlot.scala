package witdraw.plots

import io.github.quafadas.plots.SetupVega.{*, given}

/** Several plots in one, filled row by row. */
private[plots] object concatPlot:

  val spec = VegaPlot.fromResource("witdraw/plots/concat.vl.json")

  def apply(columns: Int)(plots: VegaSpec[?]*) =
    spec.overlay(
      _.columns := columns,
      _.concat := plots.map(_.build()).toVector
    )
