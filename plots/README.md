# witdraw-plots

Plots of inference results, built on [dedav4s](https://github.com/Quafadas/dedav4s).

**What belongs here:** a plot belongs in this module only if it takes inference results, i.e. the
chains of a sampler and a selection from the model's result, such as `tracePlot` and `forestPlot`.

Plots of plain tensors (histograms, densities, box plots, ...) do not belong here: they need nothing
from WitDraw, only dedav4s and a Vega-Lite spec. See
[`Plots.scala`](../examples/src/main/scala/witdraw/examples/Plots.scala) in the examples for how to
write them.
