package witdraw

import dimwit.*
import dimwit.jax.Jax
import dimwit.random.Random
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

/** Stacks values along a leading axis, runs functions vectorised over it, and
  * splits the results again, at the level of their pytrees, so that the
  * values may be of any [[TensorTree]].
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

  /** `f` run once, vectorised, for every entry along the leading axis of
    * `stacked`, a pytree of `In`s stacked as by [[stack]]: the result of each
    * entry, in order.
    */
  def vmap[In, B](stacked: py.Any, n: Int)(f: In => B)(using
      in: TensorTree[In],
      out: TensorTree[B]
  ): Seq[B] =
    // Without traceStack, an exception in `f` reaches the caller as a bare
    // Python RuntimeError holding only its message, its type and trace lost.
    val fpy = (entry: Jax.PyDynamic) =>
      OnError.traceStack:
        out.toPyTree(f(in.fromPyTree(entry)))
    val results = Jax.jax_helper.vmap(fpy, 0)(stacked)
    unstackTree(results, n).as[Seq[py.Dynamic]].map(out.fromPyTree(_))

  private lazy val unstackTree: py.Dynamic = py.eval(
    "lambda tree, n: (lambda jax: [jax.tree_util.tree_map(lambda x: x[i], tree) for i in range(n)])(__import__('jax'))"
  )

  /** `n` keys split from `key`, stacked along a leading axis. */
  def keys(key: Random.Key, n: Int): py.Dynamic =
    require(n > 0, s"the number of draws must be positive, but is $n")
    TensorTree[Tensor1[Draw, Random.Key]].toPyTree(key.splitToTensor(Axis[Draw] -> n)).as[py.Dynamic]
