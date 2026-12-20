package witdraw.examples

import dimwit.*
import io.github.quafadas.plots.SetupVega.{*, given}

import scala.NamedTuple.NamedTuple
import scala.annotation.targetName
import scala.compiletime.constValueTuple

/** Generic plots of tensors, shared by the examples. WitDraw itself only has
  * plots of inference results; these show how to write others, with dedav4s and
  * a Vega-Lite spec in the resources.
  */
object Plots:

  private val histogramSpec = VegaPlot.fromResource("witdraw/examples/histogram.vl.json")
  private val densitySpec = VegaPlot.fromResource("witdraw/examples/density.vl.json")
  private val densitiesSpec = VegaPlot.fromResource("witdraw/examples/densities.vl.json")
  private val boxSpec = VegaPlot.fromResource("witdraw/examples/box.vl.json")
  private val gridSpec = VegaPlot.fromResource("witdraw/examples/grid.vl.json")

  /** Histogram of samples; Vega-Lite does the binning. */
  def histogramPlot[S: Label](data: Tensor1[S, Float32]) =
    histogramSpec.overlay(_.data.values := data.toArray.toSeq.map(v => (value = v)))

  /** Kernel density estimate of samples, computed by Vega-Lite. */
  def densityPlot[S: Label](data: Tensor1[S, Float32]) =
    densitySpec.overlay(_.data.values := data.toArray.toSeq.map(v => (value = v)))

  private def densitiesOf[L: Label, S: Label](data: Tensor2[L, S, Float32], names: Seq[String]) =
    val numSeries = data.shape(Axis[L])
    require(names.size == numSeries, s"Expected $numSeries series names, got ${names.size}")
    val values = names
      .zip(data.toArray)
      .flatMap((name, samples) => samples.toSeq.map(v => (series = name, value = v)))
    densitiesSpec.overlay(_.data.values := values)

  /** One density per index of the L axis, named after the axis. */
  @targetName("densityPlotNumbered")
  def densityPlot[L: Label, S: Label](data: Tensor2[L, S, Float32]) =
    densitiesOf(data, (0 until data.shape(Axis[L])).map(i => s"${summon[Label[L]].name}_$i"))

  /** One named density per index of the L axis, of the samples along S. */
  @targetName("densityPlotNamed")
  def densityPlot[L: Label, S: Label](data: Tensor2[L, S, Float32], names: Seq[String]) =
    densitiesOf(data, names)

  type TensorAxes[V <: Tuple] = Tuple.Union[V] match
    case dimwit.tensor.Tensor[t, Float32] => t

  type ElemLabel[V <: Tuple] = TensorAxes[V] match
    case Tuple1[s] => s

  /** Box plot over a named tuple of groups, e.g.
    * `boxplot((control = xs, treated = ys)).plot()`. The field names label the
    * groups on the x-axis.
    */
  inline def boxplot[N <: Tuple, V <: Tuple](
      groups: NamedTuple[N, V]
  )(using Label[ElemLabel[V]]) =
    boxplotOf(
      constValueTuple[N].toList.asInstanceOf[List[String]],
      groups.toTuple.toList.asInstanceOf[List[Tensor1[ElemLabel[V], Float32]]]
    )

  def boxplotOf[L: Label](labels: Seq[String], tensors: Seq[Tensor1[L, Float32]]) =
    val values = labels
      .zip(tensors)
      .flatMap((label, tensor) => tensor.toArray.toSeq.map(v => (group = label, value = v)))
    boxSpec.overlay(_.data.values := values)

  /** Several plots in one, filled row by row. */
  def plotGrid(columns: Int)(plots: VegaSpec[?]*) =
    gridSpec.overlay(
      _.columns := columns,
      _.concat := plots.map(_.build()).toVector
    )
