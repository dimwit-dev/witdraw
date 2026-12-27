package witdraw

import dimwit.*
import dimwit.stats.Distribution

/** Runs `model` with the given sites set to values from outside, whatever
  * their distributions say: the do operator of causal inference, e.g.
  * `p(y | do(x))`.
  *
  * {{{
  * // what happens to the outcome if everyone is treated?
  * ForwardSampler.run(key)(intervene(Treatment := treated)(model))
  *
  * // the same, at each draw of a posterior
  * chain.samplesOf(key, intervene(Treatment := treated)(model))
  * }}}
  *
  * The rest of the model sees the value, as with [[observe]], but the site is
  * no longer a random variable of the program: its statement, and so its factor
  * of the joint density, is gone. So the value says nothing about the causes
  * of the site, while an observed value does.
  *
  * The statements of the model are read as its causal mechanisms, each site
  * being caused by what its distribution is computed from. So intervene on the
  * model itself, and transform the result:
  * `marginalize(Z)(intervene(X := x)(model))`. A program with sites summed out
  * or sampled last has the same joint distribution, but some of its statements
  * are no longer mechanisms of the model, and to intervene on one of these is
  * an error.
  *
  * It is also an error to intervene on a site twice, on an observed site, or on
  * a site the model never samples, or to run a model that samples a site more
  * than once.
  */
def intervene[A](interventions: Observation[?, ?]*)(model: ProbProg[A])(using ProbContext): A =
  intercept("intervened on", "intervene", interventions.map(o => o.site -> o.value))(
    [T <: Tuple, V] =>
      (statement: SampleStatement[T, V], value: Tensor[?, ?], _: ProbContext) =>
        val name = statement.site.name
        if statement.value.isDefined then
          throw IllegalArgumentException(
            s"Site '$name' is intervened on, but its value is fixed already, e.g. it is observed inside the intervene block."
          )
        if MaybeReordered.isReordered(statement.distribution) then
          throw IllegalArgumentException(
            s"Site '$name' is intervened on in a program with sites summed out or sampled last, where its distribution " +
              "is no longer the one the model gives it. Intervene on the model first, e.g. " +
              s"marginalize(Z)(intervene($name := x)(model)) instead of intervene($name := x)(marginalize(Z)(model))."
          )
        // not passed on: the program has no such site any more
        value.asInstanceOf[Tensor[T, V]]
  )(model)

/** A distribution made by a program transformation, which knows whether it is
  * still the one the model gives the site, given its causes. It is not if the
  * transformation wrote the joint distribution in another order, e.g. with a
  * common cause summed out: then [[intervene]] cannot be used on the site.
  */
private[witdraw] trait MaybeReordered:
  def reordered: Boolean

private[witdraw] object MaybeReordered:
  def isReordered(distribution: Distribution[?, ?]): Boolean = distribution match
    case d: MaybeReordered => d.reordered
    case _                 => false
