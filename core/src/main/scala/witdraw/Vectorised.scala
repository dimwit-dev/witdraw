package witdraw

import dimwit.*
import dimwit.jax.Jax
import dimwit.random.Random
import dimwit.tensortree.TensorTree
import me.shadaj.scalapy.py
import me.shadaj.scalapy.py.SeqConverters
import scala.collection.mutable

/** Code run once for every entry along a leading axis, vectorised, whose
  * sites are sent out one at a time, each once for all entries: what a
  * [[Plate]] does with its items and [[sumOut]] with the values of the site
  * it sums out.
  *
  * The sites are sent out in the order in which the code samples them: a
  * site's distribution may depend on the values of the sites before it,
  * which are known once they have been sent out. So the code runs again for
  * every site: up to the first site without a value, see [[sendAll]], and to
  * draw or score a site, given the sites before it, see [[runEntries]].
  *
  * What differs is how the entries are combined into the site sent out, see
  * [[send]]: the items of a plate are stacked, each with values of its own;
  * the values of `z` are mixed, all sharing the values of the other sites.
  */
private[witdraw] abstract class Vectorised[A](outer: ProbContext):

  /** The entries, along the leading axis, as a pytree. */
  protected def entries: py.Dynamic

  /** Whether each entry has a value of its own for every site, along the
    * leading axis, or the entries share them.
    */
  protected def perEntry: Boolean

  /** Whether a run weighs each entry by the log-density of the sites with a
    * value, see [[Out.logWeights]].
    */
  protected def weighs: Boolean

  /** The code of one entry. */
  protected def code(entry: py.Dynamic)(using ItemContext): A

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
      * [[Vectorised.boundsOf]].
      */
    def bounds: py.Dynamic = raw.bracketAccess(3)

    /** The value of the first site without a value, if fixed in the code. */
    def observed: py.Dynamic = raw.bracketAccess(4)

  /** What a run computes, besides the weights and the first unknown site. */
  protected enum Target:
    case None

    /** Draw `site` with the key in `keys`, see [[perEntry]]. */
    case Draw(site: SiteDef[?, ?], keys: py.Dynamic)

    /** The log-density of `site` at the value in `values`, see [[perEntry]]. */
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

  /** The code of every entry, vectorised, with the sites in `fixed` set to
    * their values. A site without value, which is not the target, gets its
    * fixed value or a placeholder drawn with a fixed key, so that the code
    * runs on: the target only depends on the sites before it.
    */
  protected def runEntries(
      fixed: Map[SiteDef[?, ?], py.Dynamic],
      target: Target,
      resultTree: Option[TensorTree[A]] = None
  ): (Out, Option[Unknown]) =
    val fixedSites = fixed.keys.toVector
    val (targetSite, targetData) = target match
      case Target.None             => (scala.None, py.None)
      case Target.Draw(site, keys) => (Some(site), keys)
      case Target.Score(site, xs)  => (Some(site), xs)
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
        val fixedHere = input.bracketAccess(2)
        val targetHere = input.bracketAccess(3)
        var logW = Tensor0(0f)
        var targetOut: py.Any = py.None
        var bounds: py.Any = py.None
        var observedValue: py.Any = py.None
        val sampled = mutable.Set.empty[SiteDef[?, ?]]

        val ctx = new Handler(outer) with ItemContext:
          // entries with values of their own draw independently: each gets
          // keys of its own, from the key outside and its index
          override def ask[R](query: Query[R]): R = query match
            case r: Randomness if perEntry =>
              outer.ask(r).map(_.foldIn(index))
            case _ => outer.ask(query)

          def sample[T <: Tuple, V](statement: SampleStatement[T, V]): Tensor[T, V] =
            val site = statement.site
            if !sampled.add(site) then throw sampledTwice(site)
            val tree = TensorTree.tensor[T, V](using site.labels)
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
                    if firstUnknown.isEmpty then
                      firstUnknown = Some(Unknown(site, statement.support, statement.value.isDefined))
                      bounds = Vectorised.boundsOf(statement.support, tree)
                      observedValue = statement.value.map(tree.toPyTree).getOrElse(py.None)
                    statement.value.getOrElse(statement.distribution.sample(Random.Key(0)))

        val result = code(entry)(using ctx)
        val w = if weighs then TensorTree.tensor[EmptyTuple, Float32].toPyTree(logW) else py.None
        val resultOut = resultTree.map(_.toPyTree(result)).getOrElse(py.None)
        tuple(Seq(w, targetOut, resultOut, bounds, observedValue).toPythonCopy)

    val out = Jax.jax_helper.vmap(perRun, inAxes)(inputs)
    (Out(out), firstUnknown)

private[witdraw] object Vectorised:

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

  /** The first entry along the leading axis of every leaf of a pytree. */
  lazy val first: py.Dynamic =
    py.eval("lambda t: __import__('jax').tree_util.tree_map(lambda a: a[0], t)")
