package witdraw

import dimwit.*
import dimwit.tensortree.TensorTree
import scala.NamedTuple.NamedTuple
import me.shadaj.scalapy.py
import me.shadaj.scalapy.py.SeqConverters

/** The axis along which draws are stacked by [[stacked]]. */
trait Draw derives Label

extension [T <: Tuple: Labels, V](draws: Seq[Tensor[T, V]])
  /** The draws as one tensor, stacked along [[Draw]], e.g. the posterior of
    * `beta` from the samples of a chain:
    * {{{
    * chain.samples.map(_.beta).stacked                  // Tensor2[Draw, Feature, Float32]
    * chain.samples.map(_.beta).stacked.mean(Axis[Draw]) // the posterior mean of beta
    * }}}
    * It is `stack(draws, Axis[Draw])`, but fast for many draws.
    */
  def stacked: Tensor[Draw *: T, V] =
    TensorTree[Tensor[Draw *: T, V]].fromPyTree(Stacking.stack(draws))

/** A tensor with [[Draw]] in front of its axes: the type of a field of a
  * stacked named tuple, see [[stacked]].
  */
type WithDraw[X] = X match
  case Tensor[t, v] => Tensor[Draw *: t, v]

extension [N <: Tuple, V <: Tuple](draws: Seq[NamedTuple[N, V]])
  /** The draws of a record of tensors, e.g. the model's results, stacked
    * field by field along [[Draw]]: a named tuple with the same fields, each
    * with [[Draw]] in front of its axes.
    * {{{
    * val s = chain.samples.stacked   // for a model that returns (alpha = ..., beta = ...)
    * s.alpha                         // Tensor1[Draw, Float32]
    * s.beta.mean(Axis[Draw])         // the posterior mean of beta
    * }}}
    * Every field must be a tensor; to stack records with other fields, select
    * the tensors first, e.g. `samples.map(s => (points = s.mesh.points)).stacked`.
    */
  def stacked(using
      draw: TensorTree[NamedTuple[N, V]],
      all: TensorTree[NamedTuple[N, Tuple.Map[V, WithDraw]]]
  ): NamedTuple[N, Tuple.Map[V, WithDraw]] =
    all.fromPyTree(Stacking.stack(draws))

/** Stacks values along a leading axis, at the level of their pytrees, so that
  * the values may be of any [[TensorTree]].
  */
private[witdraw] object Stacking:

  /** The pytree of `xs`, every leaf stacked along a new leading axis. The
    * leaves are stacked by NumPy on the host, as JAX's `stack` of thousands of
    * arrays is slow.
    */
  def stack[P](xs: Seq[P])(using tree: TensorTree[P]): py.Dynamic =
    require(xs.nonEmpty, "nothing to stack")
    stackTrees(xs.map(tree.toNumpyTree).toPythonCopy)

  private lazy val stackTrees: py.Dynamic = py.eval(
    "lambda trees: (lambda np, jax: jax.tree_util.tree_map(" +
      "lambda *xs: jax.numpy.asarray(np.stack(xs)), *trees))(__import__('numpy'), __import__('jax'))"
  )
