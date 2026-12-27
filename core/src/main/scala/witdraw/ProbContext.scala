package witdraw

import dimwit.*
import dimwit.stats.Distribution
import scala.annotation.implicitNotFound

/** A probabilistic program that has not been run yet, e.g. a model applied to
  * its inputs: `regression(xData)`. Given a context, it runs and produces a
  * value of type A.
  */
type ProbProg[+A] = ProbContext ?=> A

/** The probabilistic context handles the sample calls of a model. Every
  * `site ~ dist` in the model becomes a call to `sample`, which returns the
  * site's value.
  *
  * An interpreter (e.g. ForwardSampler) is the outermost context: it decides
  * the value.
  *
  * A handler (e.g. observe, withTrace) is a function that takes a block of
  * model code and runs it with a new context. That context wraps the one the
  * handler was given: it sees every sample call of the block, may change or
  * record it, and passes it on. In
  * `ForwardSampler.run(key)(withTrace(observe(Y := y)(model)))`, a call goes
  * from the model to observe, then withTrace, then ForwardSampler.
  *
  * A handler may also [[ask]] the contexts outside it a [[Query]], e.g.
  * whether a site is observed further out. A handler is written as a
  * [[Handler]], which passes questions on.
  */
@implicitNotFound(
  "Sampling a site needs a ProbContext. Run the model with an interpreter, e.g. ForwardSampler.run(key)(model) or ModelScorer.run(model), or give the method a (using ProbContext) parameter."
)
trait ProbContext:
  def sample[T <: Tuple, V](statement: SampleStatement[T, V]): Tensor[T, V]

  /** The answer of the contexts from here outward to `query`. A handler
    * answers what it knows and passes the rest on, as [[Handler]] does; the
    * interpreter, the outermost context, answers what is left, usually with
    * [[Query.default]]. The queries are defined where they are used, e.g.
    * [[Fixed]], [[Randomness]].
    *
    * Abstract, so that a context says what it does with questions: a handler
    * that answered them all with their defaults would hide from the code
    * inside it what the contexts outside know, e.g. that a site is observed.
    */
  def ask[R](query: Query[R]): R

/** A context that wraps `outer`, e.g. the context of a handler: it passes
  * the questions it does not answer itself on to `outer`.
  */
abstract class Handler(outer: ProbContext) extends ProbContext:
  override def ask[R](query: Query[R]): R = outer.ask(query)

/** A question that a transformation asks the contexts outside it, with
  * answers of type `R`: the one way for what is outside a block to reach
  * into it, where statements only go out. Each query is defined next to the
  * code that asks it, e.g. [[Fixed]] and [[Randomness]].
  */
trait Query[R]:
  /** The answer when no context knows better. */
  def default: R

/** One `site ~ distribution` call, with the site's value if a handler has
  * fixed it.
  *
  * @param support
  *   the [[Support]] of the distribution
  * @param value
  *   the site's value, if a handler has fixed it: data from [[observe]], or a
  *   value inference sets, e.g. a parameter of a [[witdraw.inference.Latent]]. Interpreters use
  *   it instead of drawing, and score it.
  */
case class SampleStatement[T <: Tuple, V](
    site: SiteDef[T, V],
    distribution: Distribution[T, V],
    support: Support[T, V],
    value: Option[Tensor[T, V]]
)

/** The error for a model that samples `site` more than once, which makes
  * observing or tracing that site ambiguous.
  */
private[witdraw] def sampledTwice(
    site: SiteDef[?, ?]
): IllegalArgumentException =
  IllegalArgumentException(
    s"Site '${site.name}' is sampled more than once. Each site may appear only once in a model."
  )
