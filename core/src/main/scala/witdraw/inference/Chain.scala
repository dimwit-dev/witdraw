package witdraw
package inference

import dimwit.*
import dimwit.random.Random

/** The draws of one chain of a sampler, as from [[SamplingAlgorithm.sample]]:
  * a sequence of `(position, info)` pairs.
  *
  * A position is what the sampler moves around in, e.g. a `latent.Params`: the
  * unconstrained values of all latent sites, in one vector. [[samples]] gives
  * the model's result at each draw, the same type as a forward run of the
  * model, e.g. a prior sample:
  * {{{
  * def model(using ProbContext) =
  *   val mu = Mu ~ Normal(0f, 1f)
  *   val y = Y ~ Normal(mu, 1f)
  *   (mu = mu, y = y)
  *
  * ForwardSampler.sample(key, 1000)(model).map(_.mu)   // the prior of mu
  *
  * val latent = Latent.discover(observe(Y := yData)(model))
  * val chain = adapted.sample(key, 1000)
  * chain.samples.map(_.mu).stacked   // the posterior of mu, a Tensor1[Draw, Float32]
  * chain.numDivergent             // the divergent transitions of NUTS
  * }}}
  * `samples` runs the model at every draw, so keep its result rather than
  * calling it again.
  *
  * Several chains are a `Seq[Chain]`, e.g. for [[Diagnostics.rhat]]. A chain
  * is ordinary code, e.g. a warmup followed by sampling, so to run several at
  * the same time, run each in a `Future`:
  * {{{
  * def chain(key: Key, start: latent.Params) =
  *   val (warmupKey, sampleKey) = key.split2()
  *   val adapted = NUTS.adapt(latent, warmupKey, start)
  *   adapted.sample(sampleKey, 1000)
  *
  * val runs = keys.zip(starts).map((key, start) => Future(blocking(chain(key, start))))
  * val chains = Await.result(Future.sequence(runs), Duration.Inf)
  * Diagnostics.rhat(chains, Sigma)
  * }}}
  * A chain mostly waits for compiled JAX code, and `blocking` lets the global
  * pool give each chain a thread of its own. Chains on the CPU then run at the
  * same time; on one GPU, JAX runs them one after the other.
  */
final class Chain[P, I](val draws: Seq[(P, I)], resultKey: Random.Key):

  /** The number of draws. */
  def size: Int = draws.size

  /** Where the sampler was at each draw, e.g. a `latent.Params`; to read
    * them, use [[samples]].
    */
  def positions: Seq[P] = draws.map(_._1)

  /** The model's result at each draw. To read a quantity over all draws,
    * stack it: `samples.map(_.mu).stacked` is a `Tensor1[Draw, Float32]`.
    *
    * What the model still draws at a draw, e.g. the sites summed out with
    * [[witdraw.marginal.marginalize]], it draws with a key of its own for each draw, split from
    * the chain's: the same chain gives the same samples.
    */
  def samples[A](using model: ModelResult[P, A]): Seq[A] =
    positions.zip(resultKey.split(size)).map(model.result)

  /** What the sampler reported about each draw. */
  def infos: Seq[I] = draws.map(_._2)

  /** Whether each draw was a divergent transition. */
  def divergent(using info: SamplerInfo[I]): Seq[Boolean] = infos.map(info.isDivergent)

  def numDivergent(using SamplerInfo[I]): Int = divergent.count(identity)

  override def toString: String = s"Chain($size draws)"

/** The model's result at a `P`, e.g. at the parameters of a [[Latent]], whose
  * model returns an `A`. What the model still draws there, e.g. the sites
  * summed out with [[witdraw.marginal.marginalize]], it draws with `key`.
  */
trait ModelResult[P, +A]:
  def result(p: P, key: dimwit.random.Random.Key): A

/** What a sampler reports about each of its draws, that generic code, such as
  * diagnostics and plots, can use.
  */
trait SamplerInfo[I]:
  /** Whether the draw was a divergent transition, which only Hamiltonian
    * samplers such as [[NUTS]] can detect.
    */
  def isDivergent(info: I): Boolean

object SamplerInfo:
  /** No info, as for [[Laplace]]: no draw is divergent. */
  given SamplerInfo[Unit] = _ => false
