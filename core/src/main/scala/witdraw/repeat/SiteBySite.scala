package witdraw
package repeat

import dimwit.*
import dimwit.jax.Jax
import dimwit.random.Random
import dimwit.tensortree.TensorTree
import me.shadaj.scalapy.py
import me.shadaj.scalapy.py.SeqConverters
import scala.collection.mutable

/** Code run for several entries along a leading axis, e.g. the items of a
  * [[Plate]], the steps of a [[Markov]] chain or the values of the site that
  * [[witdraw.marginal.sumOut]] sums out, whose sites are sent out one at a time, each once for
  * all entries.
  *
  * The sites are sent out in the order in which the code samples them: a
  * site's distribution may depend on the values of the sites before it,
  * which are known once they have been sent out. So the code runs again for
  * every site: up to the first site without a value, see [[sendAll]], and to
  * draw or score a site, given the sites before it, see [[runEntries]].
  *
  * Two things differ between the runners:
  *   - how the entries are run, [[runEntries]]: all at once, under vmap, see
  *     [[Vmapped]], or, to draw the steps of a chain, one after the other,
  *     under scan; each
  *     with the context it promises its code, around an [[EntryRun]]
  *   - how the entries are combined into the site sent out, [[send]]: the
  *     items of a plate, or the steps of a chain, are stacked, each with
  *     values of its own; the values of `z` are mixed, all sharing the values
  *     of the other sites
  */
private[witdraw] abstract class SiteBySite[A](protected val outer: ProbContext):

  /** Whether a run weighs each entry by the log-density of the sites with a
    * value, see [[Out.logWeights]].
    */
  protected def weighs: Boolean

  /** Checks a statement of the code of an entry, and gives the value that
    * the entry itself sets for its site, if any.
    */
  protected def own[T <: Tuple, V](statement: SampleStatement[T, V], entry: py.Dynamic): Option[Tensor[T, V]]

  /** Sends `unknown` out, given the run that found it, and keeps its value
    * in [[known]].
    */
  protected def send(unknown: Unknown, out: Out): Unit

  /** The value of every site sent out so far. */
  protected val known = mutable.LinkedHashMap.empty[SiteDef[?, ?], py.Dynamic]

  /** The first site that a run samples without a value, its support in an
    * entry, and whether its value is fixed, e.g. observed, in the code.
    */
  protected case class Unknown(site: SiteDef[?, ?], support: Support[?, ?], observed: Boolean)

  /** What a run gives, along the leading axis. */
  protected final class Out(raw: py.Dynamic):
    /** The log-density of the sites with a value, and of the value an entry
      * sets itself, if the run [[weighs]].
      */
    def logWeights: py.Dynamic = raw.bracketAccess(0)

    /** What the target asks for: a draw, or a log-density. */
    def target: py.Dynamic = raw.bracketAccess(1)

    /** The result of the code, if asked for. */
    def result: py.Dynamic = raw.bracketAccess(2)

    /** The bounds of the support of the first site without a value, see
      * [[SiteBySite.boundsOf]].
      */
    def bounds: py.Dynamic = raw.bracketAccess(3)

    /** The value of the first site without a value, if fixed in the code. */
    def observed: py.Dynamic = raw.bracketAccess(4)

  /** What a run computes, besides the weights and the first unknown site. */
  protected enum Target:
    case None

    /** Draw `site` with the keys in `keys`, one per entry. */
    case Draw(site: SiteDef[?, ?], keys: py.Dynamic)

    /** The log-density of `site` at the values in `values`, one per entry. */
    case Score(site: SiteDef[?, ?], values: py.Dynamic)

  /** Sends out the sites the code samples, until every one has a value.
    * Returns the last run, with the result of the code, if `resultTree` is
    * given.
    */
  protected def sendAll(resultTree: Option[TensorTree[A]]): Out =
    var last: Option[Out] = None
    while last.isEmpty do
      runEntries(known.toMap, Target.None, resultTree) match
        case (out, None)          => last = Some(out)
        case (out, Some(unknown)) => send(unknown, out)
    last.get

  /** The code of every entry, with the sites in `fixed` set to their values,
    * and what the runs give, along the leading axis, with the first site
    * that they sample without a value. A site without value, which is not
    * the target, gets its fixed value or a placeholder drawn with a fixed
    * key, so that the code runs on: the target only depends on the sites
    * before it.
    */
  protected def runEntries(
      fixed: Map[SiteDef[?, ?], py.Dynamic],
      target: Target,
      resultTree: Option[TensorTree[A]] = None
  ): (Out, Option[Unknown])

  /** The site and the data of `target`: a key per entry to draw with, or a
    * value per entry to score.
    */
  protected def targetParts(target: Target): (Option[SiteDef[?, ?]], py.Any) = target match
    case Target.None             => (scala.None, py.None)
    case Target.Draw(site, keys) => (Some(site), keys)
    case Target.Score(site, xs)  => (Some(site), xs)

  /** One run of the code of one entry: what happens to every site the code
    * samples, see [[sample]], and what the run gives, see [[output]]. Not
    * tied to how the entries are run, nor to the context the code sees: the
    * runner wraps it in the context it promises its code, e.g. an
    * [[ItemContext]].
    *
    * @param index
    *   the entry's index, if the entries draw independently: then the
    *   entry's keys are the keys outside folded with it, see [[ask]]
    * @param fixedSites
    *   the sites with a value, in the order of their values in `fixedHere`
    * @param fixedHere
    *   the values of `fixedSites` for this entry
    * @param targetHere
    *   the target's data for this entry: a key to draw with, or a value to
    *   score
    * @param onUnknown
    *   gets the first site this run samples without a value
    */
  protected final class EntryRun(
      entry: py.Dynamic,
      index: Option[Tensor0[Int32]],
      fixedSites: Vector[SiteDef[?, ?]],
      fixedHere: py.Dynamic,
      target: Target,
      targetHere: py.Dynamic,
      onUnknown: Unknown => Unit
  ):
    private val targetSite = target match
      case Target.None           => scala.None
      case Target.Draw(site, _)  => Some(site)
      case Target.Score(site, _) => Some(site)
    private var logW = Tensor0(0f)
    private var targetOut: py.Any = py.None
    private var bounds: py.Any = py.None
    private var observedValue: py.Any = py.None
    private var foundUnknown = false
    private val sampled = mutable.Set.empty[SiteDef[?, ?]]

    /** The value of every site the run samples, in order, as pytrees. */
    val values = mutable.LinkedHashMap.empty[SiteDef[?, ?], py.Any]

    /** The answer to `query` asked by the code of the entry: entries that
      * draw independently get keys of their own, from the key outside and
      * their index; anything else is asked outside.
      */
    def ask[R](query: Query[R]): R = (query, index) match
      case (r: Randomness, Some(i)) => outer.ask(r).map(_.foldIn(i))
      case _                        => outer.ask(query)

    /** The value of the site of `statement` in this run, recorded in
      * [[values]].
      */
    def sample[T <: Tuple, V](statement: SampleStatement[T, V]): Tensor[T, V] =
      val site = statement.site
      if !sampled.add(site) then throw sampledTwice(site)
      val tree = TensorTree.tensor[T, V](using site.labels)
      val v = valueOf(statement, tree)
      values(site) = tree.toPyTree(v)
      v

    private def valueOf[T <: Tuple, V](statement: SampleStatement[T, V], tree: TensorTree[Tensor[T, V]]): Tensor[T, V] =
      val site = statement.site
      def weigh(v: Tensor[T, V]) =
        if weighs then logW = logW + statement.distribution.logProb(v).asFloat
        v
      own(statement, entry) match
        case Some(v) => weigh(v)
        case scala.None =>
          fixedSites.indexOf(site) match
            case i if i >= 0 => weigh(tree.fromPyTree(fixedHere.bracketAccess(i)))
            case _ if targetSite.contains(site) =>
              target match
                case Target.Draw(_, _) =>
                  val v = statement.distribution.sample(Random.Key(targetHere))
                  targetOut = tree.toPyTree(v)
                  v
                case _ =>
                  val v = tree.fromPyTree(targetHere)
                  targetOut = TensorTree.tensor[EmptyTuple, Float32]
                    .toPyTree(statement.distribution.logProb(v).asFloat)
                  v
            case _ =>
              if !foundUnknown then
                foundUnknown = true
                bounds = SiteBySite.boundsOf(statement.support, tree)
                observedValue = statement.value.map(tree.toPyTree).getOrElse(py.None)
                onUnknown(Unknown(site, statement.support, statement.value.isDefined))
              statement.value.getOrElse(statement.distribution.sample(Random.Key(0)))

    /** What the run gives, see [[Out]], with `result`, the code's result as a
      * pytree, or none.
      */
    def output(result: py.Any): py.Dynamic =
      val w = if weighs then TensorTree.tensor[EmptyTuple, Float32].toPyTree(logW) else py.None
      py.Dynamic.global.tuple(Seq(w, targetOut, result, bounds, observedValue).toPythonCopy)

/** A runner that runs all entries at once, under vmap: the items of a
  * [[Plate]], or the values of the site that [[witdraw.marginal.sumOut]] sums out. The code
  * of an entry sees an [[ItemContext]].
  */
private[witdraw] trait Vmapped[A] extends SiteBySite[A]:

  /** The entries, along the leading axis, as a pytree. */
  protected def entries: py.Dynamic

  /** Whether each entry has a value of its own for every site, along the
    * leading axis, and draws independently, or the entries share them.
    */
  protected def perEntry: Boolean

  /** The code of one entry. */
  protected def code(entry: py.Dynamic)(using ItemContext): A

  protected def runEntries(
      fixed: Map[SiteDef[?, ?], py.Dynamic],
      target: Target,
      resultTree: Option[TensorTree[A]] = None
  ): (Out, Option[Unknown]) =
    val fixedSites = fixed.keys.toVector
    val (_, targetData) = targetParts(target)
    var firstUnknown: Option[Unknown] = scala.None

    val tuple = py.Dynamic.global.tuple
    val size = Jax.jax.tree_util.tree_leaves(entries).bracketAccess(0).shape.bracketAccess(0)
    val inputs = tuple(
      Seq(entries, Jax.jnp.arange(size), tuple(fixedSites.map(fixed).toPythonCopy), targetData).toPythonCopy
    )
    val shared: py.Any = if perEntry then 0 else py.None
    val inAxes = tuple(Seq(tuple(Seq[py.Any](0, 0, shared, shared).toPythonCopy)).toPythonCopy)

    val perRun = (input: Jax.PyDynamic) =>
      OnError.traceStack:
        val entry = input.bracketAccess(0)
        val index = TensorTree.tensor[EmptyTuple, Int32].fromPyTree(input.bracketAccess(1))
        val run = EntryRun(
          entry,
          Option.when(perEntry)(index),
          fixedSites,
          input.bracketAccess(2),
          target,
          input.bracketAccess(3),
          u => if firstUnknown.isEmpty then firstUnknown = Some(u)
        )
        val context = new Handler(outer) with ItemContext:
          def sample[T <: Tuple, V](statement: SampleStatement[T, V]): Tensor[T, V] = run.sample(statement)
          override def ask[R](query: Query[R]): R = run.ask(query)
        val result = code(entry)(using context)
        run.output(resultTree.map(_.toPyTree(result)).getOrElse(py.None))

    val out = Jax.jax_helper.vmap(perRun, inAxes)(inputs)
    (Out(out), firstUnknown)

private[witdraw] object SiteBySite:

  /** The bounds of `support` as a pytree: the lower bound, a pair of bounds,
    * or none.
    */
  def boundsOf[T <: Tuple, V](support: Support[T, V], tree: TensorTree[Tensor[T, V]]): py.Any =
    def pair(lo: Tensor[T, V], hi: Tensor[T, V]) =
      py.Dynamic.global.tuple(Seq(tree.toPyTree(lo), tree.toPyTree(hi)).toPythonCopy)
    support match
      case Support.GreaterThan(lo)  => tree.toPyTree(lo)
      case Support.Interval(lo, hi) => pair(lo, hi)
      case Support.Integers(lo, hi) => pair(lo, hi)
      case _                        => py.None

  /** A support of the same kind as `support`, for values of type `tree`,
    * with the bounds `bounds`, see [[boundsOf]]; none for supports with a
    * shape of their own, such as a simplex.
    */
  def withBounds[T <: Tuple, V](
      support: Support[?, ?],
      bounds: py.Dynamic,
      tree: TensorTree[Tensor[T, V]]
  ): Option[Support[T, V]] =
    def t(b: py.Dynamic) = tree.fromPyTree(b)
    val s: Option[Support[?, ?]] = support match
      case Support.Real()         => Some(Support.Real[T, V]())
      case Support.GreaterThan(_) => Some(Support.GreaterThan(t(bounds)))
      case Support.Interval(_, _) => Some(Support.Interval(t(bounds.bracketAccess(0)), t(bounds.bracketAccess(1))))
      case Support.Integers(_, _) => Some(Support.Integers(t(bounds.bracketAccess(0)), t(bounds.bracketAccess(1))))
      case Support.Booleans()     => Some(Support.Booleans[T]())
      case Support.Discrete()     => Some(Support.Discrete[T, V]())
      case _                      => None
    s.map(_.asInstanceOf[Support[T, V]])

  /** A support of the same kind as `support`, for values of type `tree`,
    * with the bounds `bounds`: [[withBounds]], or else `support` itself if
    * its kind fixes all values, e.g. a simplex, or else unknown.
    */
  def sameKind[T <: Tuple, V](
      support: Support[T, V],
      bounds: py.Dynamic,
      tree: TensorTree[Tensor[T, V]]
  ): Support[T, V] =
    withBounds(support, bounds, tree).getOrElse:
      support match
        case s @ (Support.Simplex() | Support.Ordered() | Support.CorrelationMatrix()) => s
        case _                                                                        => Support.Unknown()

  /** The first entry along the leading axis of every leaf of a pytree. */
  lazy val first: py.Dynamic =
    py.eval("lambda t: __import__('jax').tree_util.tree_map(lambda a: a[0], t)")
