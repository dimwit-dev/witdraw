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
    tree.fromPyTree(Repetition(extent, items, _ => body, itemTree).run(outer))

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
        Repetition(extent, items, i => body(itemXTree.fromPyTree(i)), itemTree).run(outer)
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
      bodyAt: py.Dynamic => ItemContext ?=> A,
      outTree: TensorTree[A]
  ):
    /** The value of every site sent out so far, all items stacked. */
    private val known = mutable.LinkedHashMap.empty[SiteDef[?, ?], py.Dynamic]

    def run(outer: ProbContext): py.Dynamic =
      var result: Option[py.Dynamic] = None
      while result.isEmpty do
        val (out, next) = runItems(known.toMap, Target.None)
        next match
          case None => result = Some(out.bracketAccess(0))
          case Some((site, support)) =>
            send(
              site.asInstanceOf[SiteDef[Tuple, Any]],
              support.asInstanceOf[Support[Tuple, Any]],
              out.bracketAccess(1),
              outer
            )
      result.get

    /** Sends `site` out, with its lifted distribution and support, and keeps
      * its value. `bounds` are the bounds of its support in every item, see
      * [[boundsOf]].
      */
    private def send[T <: Tuple, V](
        site: SiteDef[T, V],
        support: Support[T, V],
        bounds: py.Dynamic,
        outer: ProbContext
    ): Unit =
      given Labels[T] = site.labels
      // outside the plate, the site is the same object, with all items stacked
      val whole = site.asInstanceOf[SiteDef[L *: T, V]]
      val value = outer.sample(
        SampleStatement(whole, lifted(site, known.toMap), liftedSupport(support, bounds), value = None)
      )
      known(site) = TensorTree.tensor[L *: T, V].toPyTree(value).as[py.Dynamic]

    /** The support of a site, all items stacked, from its support in an item
      * and its bounds in every item, see [[boundsOf]]: the same kind of
      * support, with stacked bounds, and every item on the simplex for a
      * simplex. Other supports are unknown, so such a site cannot be latent.
      */
    private def liftedSupport[T <: Tuple: Labels, V](
        support: Support[T, V],
        bounds: py.Dynamic
    ): Support[L *: T, V] =
      val whole = TensorTree.tensor[L *: T, V]
      def stacked(b: py.Dynamic) = whole.fromPyTree(b)
      val lifted: Support[?, ?] = support match
        case Support.Real()          => Support.Real[L *: T, V]()
        case Support.GreaterThan(_)  => Support.GreaterThan(stacked(bounds))
        case Support.Interval(_, _)  =>
          Support.Interval(stacked(bounds.bracketAccess(0)), stacked(bounds.bracketAccess(1)))
        case Support.Integers(_, _)  =>
          Support.Integers(stacked(bounds.bracketAccess(0)), stacked(bounds.bracketAccess(1)))
        case Support.Booleans()      => Support.Booleans[L *: T]()
        case Support.Discrete()      => Support.Discrete[L *: T, V]()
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
          whole.fromPyTree(runItems(before, Target.Draw(site, keys.as[py.Dynamic]))._1)

        def logProb(x: Tensor[L *: T, V]): Tensor0[LogProb] =
          val xs = whole.toPyTree(x).as[py.Dynamic]
          val perItem = TensorTree.tensor[Tuple1[L], Float32]
            .fromPyTree(runItems(before, Target.Score(site, xs))._1)
          LogProb(perItem.sum)

    /** What a run of the items computes, besides their results. */
    private enum Target:
      /** Nothing: the run gives the items' results. */
      case None

      /** Draw `site` in every item, with the item's key from `keys`. */
      case Draw(site: SiteDef[?, ?], keys: py.Dynamic)

      /** The log-density of `site` at the item's value from `values`. */
      case Score(site: SiteDef[?, ?], values: py.Dynamic)

    /** The code of every item, vectorised, with the sites in `fixed` set to
      * their values. Returns what `target` asks for, along a leading axis, and
      * the first site that the code samples and that has no value yet, with
      * its support in an item. Without target, what it returns is the items'
      * results and the bounds of that support in every item.
      *
      * A site without value that is not the target gets a placeholder,
      * drawn with a fixed key, so that the code runs on: the target only
      * depends on the sites before it.
      */
    private def runItems(
        fixed: Map[SiteDef[?, ?], py.Dynamic],
        target: Target
    ): (py.Dynamic, Option[(SiteDef[?, ?], Support[?, ?])]) =
      val givenSites = fixed.keys.toVector
      val (targetSite, targetData) = target match
        case Target.None              => (scala.None, py.None)
        case Target.Draw(site, keys)  => (Some(site), keys)
        case Target.Score(site, xs)   => (Some(site), xs)
      var firstUnknown: Option[(SiteDef[?, ?], Support[?, ?])] = scala.None

      val inputs = py.Dynamic.global.tuple(
        Seq(items, py.Dynamic.global.tuple(givenSites.map(fixed).toPythonCopy), targetData).toPythonCopy
      )
      val perItem = (entry: Jax.PyDynamic) =>
        OnError.traceStack:
          val item = entry.bracketAccess(0)
          val givenItem = entry.bracketAccess(1)
          val targetItem = entry.bracketAccess(2)
          var targetOut: py.Any = py.None
          var unknownBounds: py.Any = py.None
          val sampled = mutable.Set.empty[SiteDef[?, ?]]

          val ctx = new ItemContext:
            def sample[T <: Tuple, V](statement: SampleStatement[T, V]): Tensor[T, V] =
              val site = statement.site
              checkInside(site)
              if !sampled.add(site) then throw sampledTwice(site)
              val tree = TensorTree.tensor[T, V](using site.labels)
              givenSites.indexOf(site) match
                case i if i >= 0 => tree.fromPyTree(givenItem.bracketAccess(i))
                case _ if targetSite.contains(site) =>
                  target match
                    case Target.Draw(_, _) =>
                      val v = statement.distribution.sample(Random.Key(targetItem))
                      targetOut = tree.toPyTree(v)
                      v
                    case _ =>
                      val v = tree.fromPyTree(targetItem)
                      targetOut = TensorTree.tensor[EmptyTuple, Float32]
                        .toPyTree(statement.distribution.logProb(v).asFloat)
                      v
                case _ =>
                  if firstUnknown.isEmpty then
                    firstUnknown = Some((site, statement.support))
                    unknownBounds = boundsOf(statement.support, tree)
                  statement.distribution.sample(Random.Key(0))

          val result = bodyAt(item)(using ctx)
          if targetSite.isDefined then targetOut
          else py.Dynamic.global.tuple(Seq(outTree.toPyTree(result), unknownBounds).toPythonCopy)

      val out = Jax.jax_helper.vmap(perItem, 0)(inputs)
      (out, firstUnknown)

  /** The bounds of `support`, in an item, as a pytree: the lower bound, a
    * pair of bounds, or none.
    */
  private def boundsOf[T <: Tuple, V](support: Support[T, V], tree: TensorTree[Tensor[T, V]]): py.Any =
    def pair(lo: Tensor[T, V], hi: Tensor[T, V]) =
      py.Dynamic.global.tuple(Seq(tree.toPyTree(lo), tree.toPyTree(hi)).toPythonCopy)
    support match
      case Support.GreaterThan(lo)  => tree.toPyTree(lo)
      case Support.Interval(lo, hi) => pair(lo, hi)
      case Support.Integers(lo, hi) => pair(lo, hi)
      case _                        => py.None
