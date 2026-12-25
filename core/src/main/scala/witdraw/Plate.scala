package witdraw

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
  * [[PlateBase.repeat]], so that code written for one item, which asks for it,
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
  * whole model to act inside the items, e.g. [[marginalize]], which sums out
  * a site of the plate in every item. The plate needs to know nothing about
  * them.
  */
final case class ItemTransforms(plate: PlateBase[?]) extends Query[Seq[ItemTransform]]:
  def default = Seq.empty

/** A part of a model that is repeated, once for each item along the axis
  * `L`, the items independent of each other given what the plate is passed:
  * a plate, as in plate notation.
  *
  * The code is written for one item, with sites declared per item, and runs
  * for all items at once, vectorised:
  * {{{
  * object mixture extends Model:
  *   object point extends Plate[Data]:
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
type Plate[L] = Scope.Root.Plate[L]

/** What all plates have in common; see [[Plate]]. */
trait PlateBase[L](using val axisLabel: Label[L]) extends ModelBase:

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

  /** Checks that `site` is declared in this plate, or in a model declared in
    * it, and that the type of every model on the way, which fixes the plates
    * around it, agrees with where it is declared.
    */
  private def checkInside(site: SiteDef[?, ?]): Unit =
    val plateName = path.mkString(".")
    def outside = IllegalArgumentException(
      s"Site '${site.name}' is sampled inside plate '$plateName', but it is not declared in the plate, " +
        "so it would be sampled once for every item. Sample it outside the plate and pass its value in, " +
        "or declare it in the plate."
    )
    // the scopes from the site's up to, without, this plate
    val chain = Iterator
      .iterate(Option(site.scope))(_.flatMap(_.parentScope))
      .takeWhile(_.exists(_ ne this))
      .flatten
      .toVector
    val last = chain.lastOption.getOrElse(site.scope)
    val reachesPlate = (site.scope eq this) || last.parentScope.exists(_ eq this)
    if !reachesPlate then throw outside
    chain.foreach:
      case p: PlateBase[?] =>
        throw UnsupportedOperationException(
          s"Site '${site.name}' is in plate '${p.path.mkString(".")}', inside plate '$plateName': nested plates are not supported yet."
        )
      case m: ModelBase =>
        if !m.declaredIn.exists(d => m.parentScope.exists(_ eq d)) then
          throw IllegalArgumentException(
            s"Model '${m.path.mkString(".")}' is declared in plate '$plateName', but it is an instance of a trait " +
              "that extends Model, which describes a model outside all plates: its sites would have the wrong " +
              s"type outside the plate. Make the trait extend Part instead, and write: object ${m.name} extends <the trait>, Model"
          )
      case _ => throw outside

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
  ) extends Vectorised[A](outer):

    protected def entries: py.Dynamic = items
    protected def perEntry: Boolean = true
    protected def weighs: Boolean = false

    /** The code of an item, with the transformations that the contexts
      * outside ask for wrapped around it, see [[ItemTransforms]].
      */
    private val bodyAt: py.Dynamic => ItemContext ?=> A =
      val transforms = outer.ask(ItemTransforms(PlateBase.this))
      item => transforms.foldRight[ItemContext ?=> A](itemCode(item))((t, body) => t(body))

    protected def code(item: py.Dynamic)(using ItemContext): A = bodyAt(item)

    protected def own[T <: Tuple, V](statement: SampleStatement[T, V], item: py.Dynamic): Option[Tensor[T, V]] =
      checkInside(statement.site)
      None

    def run(): py.Dynamic = sendAll(Some(outTree)).result

    /** Sends the site out, all items stacked, with its lifted distribution
      * and support.
      */
    protected def send(u: Unknown, out: Out): Unit =
      val site = u.site.asInstanceOf[SiteDef[Tuple, Any]]
      given Labels[Tuple] = site.labels
      // outside the plate, the site is the same object, with all items stacked
      val whole = site.asInstanceOf[SiteDef[L *: Tuple, Any]]
      val tree = TensorTree.tensor[L *: Tuple, Any]
      val value = if u.observed then Some(tree.fromPyTree(out.observed)) else None
      val support = liftedSupport(u.support.asInstanceOf[Support[Tuple, Any]], out.bounds)
      val v = outer.sample(SampleStatement(whole, lifted(site, known.toMap), support, value))
      known(site) = tree.toPyTree(v).as[py.Dynamic]

    /** The support of a site, all items stacked, from its support in an item
      * and its bounds in every item, see [[Vectorised.boundsOf]]: the same kind of
      * support, with stacked bounds, and every item on the simplex for a
      * simplex. Other supports are unknown, so such a site cannot be latent.
      */
    private def liftedSupport[T <: Tuple: Labels, V](
        support: Support[T, V],
        bounds: py.Dynamic
    ): Support[L *: T, V] =
      val lifted: Support[?, ?] = Vectorised.withBounds(support, bounds, TensorTree.tensor[L *: T, V]).getOrElse:
        support match
          case s: Support.Simplex[lx, ?] =>
            given Label[lx] = s.label
            Support.Rowwise[L, lx, V](Support.Simplex[lx, V]())
          case _ => Support.Unknown[L *: T, V]()
      lifted.asInstanceOf[Support[L *: T, V]]

    /** The distribution of `site`, all items stacked: each item drawn
      * independently from the site's distribution in that item, given the
      * values of the sites before it, `before`.
      */
    private def lifted[T <: Tuple, V](
        site: SiteDef[T, V],
        before: Map[SiteDef[?, ?], py.Dynamic]
    ): Distribution[L *: T, V] =
      given Labels[T] = site.labels
      val whole = TensorTree.tensor[L *: T, V]
      new Distribution[L *: T, V]:
        def sample(k: Random.Key): Tensor[L *: T, V] =
          val keys = TensorTree.tensor[Tuple1[L], Random.Key].toPyTree(k.splitToTensor(extent))
          whole.fromPyTree(runEntries(before, Target.Draw(site, keys.as[py.Dynamic]))._1.target)

        def logProb(x: Tensor[L *: T, V]): Tensor0[LogProb] =
          val xs = whole.toPyTree(x).as[py.Dynamic]
          val perItem = TensorTree.tensor[Tuple1[L], Float32]
            .fromPyTree(runEntries(before, Target.Score(site, xs))._1.target)
          LogProb(perItem.sum)
