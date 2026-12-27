package witdraw
package marginal

import dimwit.*
import dimwit.jax.Jax
import dimwit.tensortree.TensorTree
import me.shadaj.scalapy.py

/** The axis along the values of a discrete site, e.g. one summed out. */
private[witdraw] trait Choice derives Label

/** The values of a discrete site, listed from its support, for summing it
  * out: by [[SumOut]], and later along a Markov chain.
  */
private[witdraw] object DiscreteValues:

  /** The values of `site`, from its `support`, along a leading axis, as a
    * pytree. For a site of a plate, all items must have the same values. The
    * support must be computed with [[atCompileTime]], so that
    * fixed bounds are numbers also under jit; bounds computed from other
    * sites are traced, which is an error.
    */
  def of(site: SiteDef[?, ?], support: Support[?, ?]): py.Dynamic =
    def values[V](t: Tensor1[Choice, V]) = TensorTree.tensor[Tuple1[Choice], V].toPyTree(t).as[py.Dynamic]
    support match
      case Support.Integers(lo, hi) =>
        val tree = TensorTree.tensor[Tuple, Any](using site.asInstanceOf[SiteDef[Tuple, Any]].labels)
        def range(bound: Tensor[?, ?]) =
          val array = Jax.np.asarray(tree.toPyTree(bound.asInstanceOf[Tensor[Tuple, Any]]))
          (array.min().item().as[Int], array.max().item().as[Int])
        val ((loMin, loMax), (hiMin, hiMax)) =
          try (range(lo), range(hi))
          catch
            case e: Exception =>
              throw IllegalArgumentException(
                s"Site '${site.name}' is summed out, but its values depend on other sites: the bounds of its " +
                  "values must be fixed numbers."
              )
        if loMin != loMax || hiMin != hiMax then
          throw IllegalArgumentException(
            s"Site '${site.name}' is summed out, but its values differ between the items of its plate."
          )
        val ints = Array.range(loMin, hiMin)
        values(Tensor1(Axis[Choice]).fromArray(ints))
      case Support.Booleans() => values(Tensor1(Axis[Choice]).fromArray(Array(false, true)))
      case other =>
        throw IllegalArgumentException(
          s"Site '${site.name}' is summed out, but its values cannot be listed (support $other)."
        )

  /** The support of a site with these `values`, for each entry of `shape`. */
  def supportOf[T <: Tuple, V](values: py.Dynamic, shape: py.Any, tree: TensorTree[Tensor[T, V]]): Support[T, V] =
    if values.dtype.name.as[String] == "bool" then Support.Booleans[T]().asInstanceOf[Support[T, V]]
    else
      def bound(b: py.Dynamic) = tree.fromPyTree(Jax.jnp.broadcast_to(b, shape))
      Support.Integers(bound(values.bracketAccess(0)), bound(values.bracketAccess(-1) + 1))

  /** `body`, with computations that depend on no traced value done at once,
    * also under jit: JAX's `ensure_compile_time_eval`. Under jit every
    * computation is traced, also of fixed numbers such as the bounds of a
    * `DiscreteUniform(0, 3)`; in `body`, they are numbers.
    */
  def atCompileTime[A](body: => A): A =
    val context = Jax.jax.ensure_compile_time_eval()
    context.__enter__()
    try body
    finally context.__exit__(py.None, py.None, py.None)
