package witdraw

import dimwit.*
import dimwit.random.Random
import dimwit.tensortree.TensorTree
import me.shadaj.scalapy.py
import me.shadaj.scalapy.py.SeqConverters
import witdraw.inference.Chain

/** Whether the run draws values, and if so the key for `site` to draw
  * something that is not a site with, e.g. the value of a site summed out,
  * for the model's result: a key no site gets. The answer is a fact about
  * the run: asking again gives the same key, and different sites get
  * independent keys. [[ForwardSampler]] answers with a key; interpreters
  * that do not draw, e.g. [[ModelScorer]], answer none.
  */
final case class Randomness(site: SiteDef[?, ?]) extends Query[Option[Random.Key]]:
  def default = None

/** Runs a model forward: free sites are drawn from their distributions,
  * sites whose value a handler fixed, e.g. observed ones, keep that value. The
  * result is the model's own return value.
  */
object ForwardSampler:
  def run[A](key: Random.Key)(model: ProbProg[A]): A =
    model(using
      new ProbContext:
        // the keys of the sites, and apart from them, the key that
        // Randomness is answered from
        private val (siteKey, otherKey) = key.split2()
        private var nextKey = siteKey

        private def freshKey(): Random.Key =
          val (keep, use) = nextKey.split2()
          nextKey = keep
          use

        def sample[T <: Tuple, V](
            statement: SampleStatement[T, V]
        ): Tensor[T, V] =
          statement.value.getOrElse(statement.distribution.sample(freshKey()))

        override def ask[R](query: Query[R]): R = query match
          case Randomness(site) =>
            Some(otherKey.foldIn(site.name.hashCode & 0x7fffffff))
          case _ => query.default
    )

  /** `n` independent runs of `model`, each with its own key, split from
    * `key`, e.g. draws from the prior predictive distribution:
    * {{{
    * val priorPredictive = ForwardSampler.sample(key, 1000)(model(x))
    * priorPredictive.map(_.y).stacked    // Tensor2[Draw, Sample, Float32]
    * }}}
    * The runs are one vectorised run of the model, so it must not read the
    * values it draws on the host, e.g. with `.item`; such a model can be run
    * with [[run]], once per key.
    */
  def sample[A](key: Random.Key, n: Int)(model: ProbProg[A])(using TensorTree[A]): Seq[A] =
    Stacking.vmap(Stacking.keys(key, n), n)((k: Tensor0[Random.Key]) => run(k.item)(model))

  /** One run of a model for each draw of `chain`, each with its own key, split
    * from `key`. `model` gets the model's result at the draw, as in
    * `chain.samples`, e.g. draws from the posterior predictive distribution,
    * with the parameters fixed to each draw of the posterior:
    * {{{
    * ForwardSampler.sample(key, chain): s =>
    *   observe(Alpha := s.alpha, Sigma := s.sigma):
    *     model(x)
    * }}}
    * As for [[sample]], the runs are one vectorised run.
    */
  def sample[P, R, A](key: Random.Key, chain: Chain[P, ?])(using
      result: ModelResult[P, R],
      positionTree: TensorTree[P]
  )(model: R => ProbProg[A])(using TensorTree[A]): Seq[A] =
    val n = chain.size
    val stacked = py.Dynamic.global.tuple(Seq(Stacking.keys(key, n), Stacking.stack(chain.positions)).toPythonCopy)
    Stacking.vmap(stacked, n): (e: (Tensor0[Random.Key], P)) =>
      val (runKey, resultKey) = e._1.item.split2()
      run(runKey)(model(result.result(e._2, resultKey)))

/** Computes the log-density of a model in which every site has a value, e.g.
  * the unnormalised log posterior of a model observed on data, with the
  * parameters set by a [[Latent]]. A free site is an error.
  */
object ModelScorer:
  def run[A](model: ProbProg[A]): Tensor0[Float32] = runWithResult(model)._2

  /** The model's result, and its log-density. */
  def runWithResult[A](model: ProbProg[A]): (A, Tensor0[Float32]) =
    var logProb = Tensor0(0f)
    val result = model(using
      new ProbContext:
        def sample[T <: Tuple, V](
            statement: SampleStatement[T, V]
        ): Tensor[T, V] =
          val value = statement.value.getOrElse:
            throw IllegalArgumentException(
              s"Site '${statement.site.name}' is free, but ModelScorer needs every site to have a value (use observe, or Latent for the parameters)."
            )
          logProb = logProb + statement.distribution.logProb(value).asFloat
          value

        // the outermost context, which draws nothing: e.g. to Randomness,
        // it answers none
        def ask[R](query: Query[R]): R = query.default
    )
    (result, logProb)
