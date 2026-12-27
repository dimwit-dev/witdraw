package witdraw
package inference

import dimwit.*
import dimwit.random.Random
import dimwit.tensortree.{TensorTree, TreeOf}
import witdraw.inference.ModelResult

/** The axis of [[Latent.Params]]: the unconstrained values of all latent sites,
  * one after the other.
  */
trait LatentDim derives Label

/** The latent sites of a model, found by tracing one forward run.
  *
  * Inference moves in `latent.Params`: the unconstrained values of all latent
  * sites, in one vector, e.g. a starting value or a draw of NUTS. What you
  * read is what the model returns: `latent.result(params)` at given
  * parameters, and `chain.samples` at every draw of a chain, the same type as
  * a forward run of the model.
  *
  * {{{
  * def model(using ProbContext) =
  *   val sigma = Sigma ~ HalfNormal(0f, 1f)
  *   val y = Y ~ Normal.isotropic(mu, sigma)
  *   (sigma = sigma, y = y)
  *
  * val latent = Latent.discover(observe(Y := yData)(model))
  * val chain = NUTS.adapt(latent, warmupKey, latent.init).sample(key, 1000)
  * chain.samples.map(_.sigma)     // always positive
  * latent.result(latent.init).sigma
  * }}}
  *
  * The latent sites are laid out in the parameters by a [[ParamLayout]].
  * Sites summed out with [[witdraw.marginal.marginalize]] are not latent sites: the model
  * itself sums them out.
  */
sealed abstract class Latent private (
    model: ProbProg[Any],
    layout: ParamLayout,
    resultTree: TensorTree[?]
):
  import Latent.traceOf

  /** What inference algorithms keep for this latent, e.g. compiled kernels,
    * so that later calls, e.g. for further chains, reuse them. It lives with
    * the latent, as what it keeps refers to the latent's log-density, and is
    * dropped with it.
    */
  private val caches = scala.collection.concurrent.TrieMap.empty[Latent.CacheKey[?], Any]

  /** The value kept under `key`, made by `make` on first use. */
  private[witdraw] def cached[A](key: Latent.CacheKey[A])(make: => A): A =
    caches.getOrElseUpdate(key, make).asInstanceOf[A]

  /** The type of what the model returns, e.g. a named tuple of tensors. It is
    * inferred from the model, so it only needs a name where it is written
    * down, e.g. `(r: latent.Result) => r.sigma`.
    *
    * A function that returns a latent keeps it only if its result type is
    * inferred: declared as plain `Latent`, the result's fields are lost.
    */
  type Result

  /** Values for the latent sites of the model: their unconstrained values, in
    * one vector. This is where inference algorithms move, e.g. a starting value
    * or a draw, not something to read: [[result]] gives the model's result at
    * them.
    */
  opaque type Params = Tensor1[LatentDim, Float32]

  object Params:
    given TensorTree[Params] = TensorTree.tensor[Tuple1[LatentDim], Float32]
    given TreeOf[Params, Float32] = TreeOf.tensor[Tuple1[LatentDim], Float32]
    given ModelResult[Params, Result] = result(_, _)

  private given TensorTree[Result] = resultTree.asInstanceOf[TensorTree[Result]]

  /** The latent sites, in the order in which the model samples them. */
  def sites: Seq[SiteDef[?, ?]] = layout.sites

  /** The model with every latent site set to its value at `params`. Returns
    * the model's result and the log-Jacobian of the bijectors.
    */
  private def at(params: Flat): ProbProg[(Any, Tensor0[Float32])] =
    layout.substitute(params)(model)

  /** The entries of `site` in a vector over the parameters, e.g. a gradient or
    * the diagonal of a mass matrix, as they stand: unconstrained, without its
    * bijector. Unlike [[result]], it does not treat `params` as a point.
    */
  private[witdraw] def partOf(site: SiteDef[?, ?])(params: Params): Tensor1[LatentDim, Float32] =
    layout.slotOf(site).part(params)

  /** The model's result at `params`: the model run with the latent sites set to
    * their values at `params`, and the observed sites to their data. The same
    * type as a forward run of the model, e.g. a prior sample, so prior and
    * posterior samples are read the same way.
    *
    * Sites summed out with [[witdraw.marginal.marginalize]] are drawn from their posterior given
    * the parameters, with `key`, so the result of a draw of a chain is a draw
    * of the joint posterior; `chain.samples` gives every draw a key of its
    * own. Nothing else is drawn.
    */
  def result(params: Params, key: Random.Key): Result = compiledResult(params, key)

  /** The model's result at `params`, with the sites summed out drawn with a
    * fixed key: the same draw for the same parameters.
    */
  def result(params: Params): Result = result(params, Random.Key(0))

  /** The model's result at the parameters, compiled once. */
  private val compiledResult: (Flat, Random.Key) => Result =
    jit((p: Flat, k: Random.Key) => ForwardSampler.run(k)(at(p))._1.asInstanceOf[Result])

  /** The log-density of the model at `params`, without and with the
    * log-Jacobian of the bijectors.
    */
  private def logJoint(params: Flat): (Tensor0[Float32], Tensor0[Float32]) =
    val ((_, logJacobian), logDensity) = ModelScorer.runWithResult(at(params))
    (logDensity, logDensity + logJacobian)

  /** Starting values for inference: the values of the traced run. */
  def init: Params = initWith()

  /** Starting values for inference: the given values for some sites, e.g.
    * `latent.initWith(Sigma := Tensor0(1f))`, and the values of the traced run
    * for the others.
    *
    * Every value must lie inside its support, e.g. be positive for a
    * `HalfNormal` site or increasing for an `Ordered` one. A traced value can
    * lie outside when given values move the support of another site, e.g.
    * `X ~ Uniform(0, sigma)` with a smaller given sigma, and then that site
    * needs a given value too.
    */
  def initWith(values: Observation[?, ?]*): Params =
    if values.isEmpty then layout.initial
    else
      val givenValues: Map[SiteDef[?, ?], Tensor[?, ?]] =
        values.map(o => layout.slotOf(o.site).site -> o.value).toMap
      def startValue(slot: ParamLayout.Slot[?]): Tensor[?, ?] =
        givenValues.getOrElse(slot.site, slot.traced)
      // the supports at the starting values, as a support may depend on
      // other sites
      val atStart = traceOf(observe(layout.slots.map(s => s.observation(startValue(s)))*)(model))
      layout.pack(
        startValue,
        slot => atStart.entry(slot.site).get.support,
        slot => if givenValues.contains(slot.site) then "given" else "traced"
      )

  /** Random starting values for inference, as in Stan: every unconstrained
    * value is drawn uniformly between `-radius` and `radius`. Since they are
    * unconstrained, the values always lie inside the supports.
    *
    * Use it to start several chains from different positions, e.g.
    * `key.split(4).map(latent.initRandom(_))`.
    */
  def initRandom(key: Random.Key, radius: Float = 2f): Params =
    layout.random(key, radius)

  /** The log-density to sample from, e.g. with NUTS: the density of the
    * unconstrained values, which is the density of the model times the
    * Jacobian of the bijectors.
    */
  def logDensity(params: Params): Tensor0[Float32] = logJoint(params)._2

  /** The log-density of the model, observed on the sites' values at `params`.
    * Maximise this one to find the posterior mode: unlike [[logDensity]], its
    * maximum does not depend on the bijectors.
    */
  def modelLogDensity(params: Params): Tensor0[Float32] = logJoint(params)._1

object Latent:

  /** The key of something an inference algorithm keeps with a latent, of type
    * `A`, e.g. NUTS's compiled kernel. Keys are compared by identity, so each
    * algorithm declares its own.
    */
  private[witdraw] final class CacheKey[A]

  /** Runs `model` forward once, and collects its latent sites: the sites that
    * are not observed. The values of that run are the default starting point,
    * [[Latent.init]].
    *
    * The run uses a fixed key: which sites are latent cannot depend on the
    * values drawn, so the key only decides the default starting point. Use
    * [[Latent.initWith]] to start elsewhere.
    *
    * The parameters are meant for gradient-based inference, so every latent
    * site must be continuous (`Float32`); a discrete latent site is an error,
    * unless it is summed out with [[witdraw.marginal.marginalize]].
    *
    * Each latent site is sampled through the [[Bijector]] of the [[Support]]
    * of its distribution, e.g. on the log scale for `HalfNormal`, by
    * stick-breaking for `Dirichlet`, or as increasing values for `Ordered`.
    * The bijector is built anew in every run of the model, so a support may
    * depend on other sites, e.g. `X ~ Uniform(0, sigma)`. Increasing values
    * come from the distribution `Ordered`, e.g.
    * `Mu ~ Ordered(Normal(0f, 10f), Axis[Comp] -> k)`. A latent site whose
    * support is unknown is an error.
    *
    * The model must return a tensor tree, e.g. a named tuple of tensors: its
    * result is a sample of the posterior, see [[Latent.result]]. The result is
    * compiled, so reading the samples of a chain is fast. As in all of
    * inference, the model is traced: it may not read a value that depends on a
    * latent site with `.item`, but must use tensor operations instead, e.g.
    * `where` for a branch.
    */
  def discover[A](model: ProbProg[A])(using resultTree: TensorTree[A]): Latent {
    type Result = A
  } =
    val tr = traceOf(model)
    val latentSites = tr.latentSites

    for site <- latentSites if tr(site).dtype != DType.Float32 do
      throw IllegalArgumentException(
        s"Site '${site.name}' is ${tr(site).dtype}, but latent sites must be continuous (Float32). " +
          s"Observe it, or sum it out with marginalize(${site.name})."
      )
    // latent sites are Float32, as checked above
    val layout = ParamLayout.of(
      latentSites.map(tr.entry(_).get.asInstanceOf[TraceEntry[Tuple, Float32]])
    )
    new Latent(model, layout, resultTree):
      type Result = A

  /** The trace of a forward run of `model`. When every latent site is filled
    * in, as by `observe` or `substitute`, nothing is drawn, and the key does
    * not matter.
    */
  private def traceOf(model: ProbProg[Any], key: Random.Key = Random.Key(0)) =
    ForwardSampler.run(key)(withTrace(model))._2
