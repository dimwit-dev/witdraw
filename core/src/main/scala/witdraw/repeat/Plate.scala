package witdraw
package repeat

import dimwit.*
import dimwit.jax.Jax
import dimwit.random.Random
import dimwit.stats.{Distribution, LogProb}
import dimwit.tensor.Labels
import dimwit.tensortree.TensorTree
import me.shadaj.scalapy.py
import me.shadaj.scalapy.py.SeqConverters
import scala.NamedTuple.NamedTuple
import scala.collection.mutable

/** A tensor type with the axis `L` in front of its axes. */
type WithAxis[L] = [X] =>> X match
  case Tensor[t, v] => Tensor[L *: t, v]

/** The context of the code of one item of a [[Plate]]. It exists only inside
  * [[Plate.repeat]], so that code written for one item, which asks for it,
  * cannot run anywhere else.
  */
@scala.annotation.implicitNotFound(
  "This is the code of one item of a plate: it runs only inside the plate's repeat, e.g. point.repeat(Axis[Data] -> n)(point(...)), which runs it for every item."
)
trait ItemContext extends ProbContext

/** A transformation of the code of one item of a plate, e.g. summing out a
  * site of the item.
  */
trait ItemTransform:
  def apply[A](body: ItemContext ?=> A): ItemContext ?=> A

/** The transformations that the contexts outside ask `plate` to apply to the
  * code of every item, outermost first: the way for a transformation of a
  * whole model to act inside the items, e.g. [[witdraw.marginal.marginalize]], which sums out
  * a site of the plate in every item. The plate needs to know nothing about
  * them.
  */
final case class ItemTransforms(plate: Plate[?]) extends Query[Seq[ItemTransform]]:
  def default = Seq.empty

/** A part of a model that is repeated, once for each item along the axis
  * `L`, the items independent of each other given what the plate is passed:
  * a plate, as in plate notation.
  *
  * The code is written for one item, with sites declared per item, and runs
  * for all items at once, vectorised:
  * {{{
  * object mixture extends Model:
  *   object point extends Plate[Data], Model:
  *     object Z extends Site[Tensor0[Int32]]
  *     object Y extends Site[Tensor0[Float32]]
  *     def apply(theta: ..., mu: ..., sigma: ...)(using ItemContext) =
  *       val z = Z ~ Categorical(theta)
  *       (z = z, y = Y ~ Normal(mu.select(Axis[Comp].at(z)), sigma))
  *   ...
  *     val pts = point.repeat(Axis[Data] -> n)(point(theta, mu, sigma))
  *     pts.y   // Tensor1[Data, Float32]
  *
  * observe(mixture.point.Y := yData)   // yData: Tensor1[Data, Float32]
  * }}}
  *
  * An item sees what the plate is passed, which is shared by all items, and
  * its own values, never those of other items. That is what makes the items
  * independent.
  *
  * Seen from outside, a site of the plate has the plate's axis in front, see
  * [[Scope.ScopedSite.All]]. So does a site of a model declared in the plate,
  * which has its own values for every item, e.g. an instance of a [[Part]]:
  * `object effect extends Linear, Model`.
  */
trait Plate[L] extends RepeatedScope[L]:
  private given Label[L] = axisLabel

  protected def kind: String = "plate"
  protected def unit: String = "item"

  /** `body`, run for `extent.size` items, the results stacked along `L`. */
  def repeat[N <: Tuple, Vs <: Tuple](extent: AxisExtent[L])(
      body: ItemContext ?=> NamedTuple[N, Vs]
  )(using
      outer: ProbContext,
      itemTree: TensorTree[NamedTuple[N, Vs]],
      tree: TensorTree[NamedTuple[N, Tuple.Map[Vs, WithAxis[L]]]]
  ): NamedTuple[N, Tuple.Map[Vs, WithAxis[L]]] =
    val items = Jax.jnp.arange(extent.size)
    tree.fromPyTree(Repetition(extent, items, _ => body, itemTree, outer).run())

  /** `body` run for every entry of `x` along `L`, e.g. the features of every
    * data point, the results stacked along `L`.
    */
  def repeatOver[T <: Tuple: Labels, V](x: Tensor[L *: T, V]): Over[T, V] = Over(x)

  /** [[repeatOver]] with its data given. A class of its own, so that the type
    * of the data is fixed before the body is typed, and the body's result type
    * can be inferred.
    */
  final class Over[T <: Tuple: Labels, V](x: Tensor[L *: T, V]):
    def apply[N <: Tuple, Vs <: Tuple](
        body: Tensor[T, V] => ItemContext ?=> NamedTuple[N, Vs]
    )(using
        outer: ProbContext,
        itemTree: TensorTree[NamedTuple[N, Vs]],
        tree: TensorTree[NamedTuple[N, Tuple.Map[Vs, WithAxis[L]]]]
    ): NamedTuple[N, Tuple.Map[Vs, WithAxis[L]]] =
      val xTree = TensorTree.tensor[L *: T, V](using summonLabels(x))
      val itemXTree = TensorTree.tensor[T, V]
      val extent = AxisExtent(Axis[L], x.shape.dimensions.head)
      val items = xTree.toPyTree(x).as[py.Dynamic]
      tree.fromPyTree(
        Repetition(extent, items, i => body(itemXTree.fromPyTree(i)), itemTree, outer).run()
      )

  private def summonLabels[T <: Tuple, V](x: Tensor[L *: T, V])(using Labels[T]): Labels[L *: T] =
    summon[Labels[L *: T]]

  /** One call of [[repeat]]: the items' inputs, along a leading axis, and the
    * code of one item.
    *
    * The handlers and the interpreter outside see each site of the plate
    * once, with all items stacked, as an ordinary site whose distribution is
    * the site's distribution lifted along `L` (see [[lifted]]). So they need
    * not know about plates: `observe` sets the whole site, `ForwardSampler`
    * draws it, `withTrace` records it.
    *
    * The sites are sent out in the order in which the code of an item samples
    * them: a site's distribution may depend on the values of the sites before
    * it, which are known once they have been sent out.
    */
  private final class Repetition[A](
      extent: AxisExtent[L],
      items: py.Dynamic,
      itemCode: py.Dynamic => ItemContext ?=> A,
      outTree: TensorTree[A],
      outer: ProbContext
  ) extends Stacked[A](extent, outer), Vmapped[A]:

    protected def entries: py.Dynamic = items
    protected def perEntry: Boolean = true

    /** The code of an item, with the transformations that the contexts
      * outside ask for wrapped around it, see [[ItemTransforms]].
      */
    private val bodyAt: py.Dynamic => ItemContext ?=> A =
      val transforms = outer.ask(ItemTransforms(Plate.this))
      item => transforms.foldRight[ItemContext ?=> A](itemCode(item))((t, body) => t(body))

    protected def code(item: py.Dynamic)(using ItemContext): A = bodyAt(item)

    def run(): py.Dynamic = sendAll(Some(outTree)).result
