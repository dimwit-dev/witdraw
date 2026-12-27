package witdraw
package marginal

import dimwit.*
import dimwit.jax.Jax
import dimwit.random.Random
import dimwit.stats.{Distribution, LogProb}
import dimwit.tensor.{Label, Labels}
import dimwit.tensortree.TensorTree
import witdraw.repeat.{ItemContext, PerEntry, Plate, RepeatedScope, SiteBySite, Vmapped}
import me.shadaj.scalapy.py
import scala.collection.mutable

/** One run of `block` with the discrete site `z` summed out: what
  * [[marginalize]] and [[sampleLast]] do for one site.
  *
  * Every other site of the block is sent out once, as an ordinary site, whose
  * distribution is its distribution given the sites of the block before it,
  * with `z` summed out:
  * {{{
  * p(s | earlier) = sum_k w_k p(s | z = k, earlier),   w_k ∝ p(z = k) p(earlier | z = k)
  * }}}
  * By the chain rule, these distributions together are the marginal
  * distribution of the block's sites, `sum_k p(z = k, sites)`. The block runs
  * once for each value of `z`, all at once, under vmap.
  *
  * If `z` is a site of a plate, it has a value for every item. The items are
  * independent, so each is summed out on its own: the block runs once for each
  * value `k`, with `z = k` in all items, and the runs are combined item by
  * item, from the log-densities of the items, see [[PerEntry]]. That is right
  * only as long as nothing outside the plate depends on `z`, which is checked,
  * see [[dependsOnZ]].
  *
  * Not yet: supports that depend on `z`.
  */
private[marginal] final class SumOut(z: SiteDef[?, ?], block: ProbProg[Any], outer: ProbContext)
    extends SiteBySite[Any](outer), Vmapped[Any]:

  /** The plate whose items each have a `z`, if any. */
  private val plate: Option[Plate[?]] =
    SumOut.repeatedAround(z) match
      case Nil               => None
      case List(p: Plate[?]) => Some(p)
      case scopes            =>
        throw UnsupportedOperationException(
          s"Site '${z.name}' is summed out, but it is in ${scopes.map(s => s"'${s.path.mkString(".")}'").mkString(", in ")}. " +
            "Only sites outside plates and chains, or in a plate that is not in another one, can be summed out so far."
        )

  /** Whether `site` has a value for every item of the plate of `z`, which it
    * does also if it is in a plate or a chain inside that plate.
    */
  private def inPlate(site: SiteDef[?, ?]): Boolean =
    plate.exists(p => SumOut.repeatedAround(site).exists(_ eq p))

  /** The values of `z`, along a leading axis, as a pytree. */
  private var zValues: py.Dynamic = py.None.as[py.Dynamic]

  /** The shape of `z`: none, or the number of items. */
  private var zShape: py.Any = py.None

  protected def entries: py.Dynamic = zValues
  protected def perEntry: Boolean = false
  protected def weighs: Boolean = true
  protected def code(entry: py.Dynamic)(using ItemContext): Any = block

  protected def own[T <: Tuple, V](statement: SampleStatement[T, V], zv: py.Dynamic): Option[Tensor[T, V]] =
    if statement.site != z then None else Some(valueOfZ(statement.site, zv))

  /** `z` with the value `zv`, in every item. */
  private def valueOfZ[T <: Tuple, V](site: SiteDef[T, V], zv: py.Dynamic): Tensor[T, V] =
    TensorTree.tensor[T, V](using site.labels).fromPyTree(Jax.jnp.broadcast_to(zv, zShape))

  /** The log-density of a site of the plate, for each item; it is zero for a
    * site outside the plate, which does not depend on `z` and so does not
    * tell its values apart. Without a plate, the log-density of the site.
    */
  override protected def logDensity[T <: Tuple, V](statement: SampleStatement[T, V], x: Tensor[T, V]): py.Dynamic =
    if plate.isEmpty then super.logDensity(statement, x)
    else if !inPlate(statement.site) then Jax.jnp.zeros(py.Dynamic.global.tuple())
    else
      statement.distribution match
        case d: PerEntry[?, ?, ?] if plate.exists(_ eq d.owner) =>
          TensorTree.tensor[Tuple1[Any], Float32](using SumOut.axis)
            .toPyTree(d.asInstanceOf[PerEntry[Any, Tuple, V]].logProbs(x.asInstanceOf[Tensor[Any *: Tuple, V]]))
            .as[py.Dynamic]
        case _ =>
          throw IllegalArgumentException(
            s"Site '${z.name}' is summed out in every item of its plate, but a handler replaced the distribution of " +
              s"'${statement.site.name}' by one that does not tell the items apart."
          )

  /** Sends out every site but `z`. Returns the log-weights of the values of
    * `z` given all of them: along the first axis, for each item, if any.
    */
  def sendSites(): py.Dynamic =
    // the sites before z do not depend on it: they are sent out as they are,
    // and then z's values are read from its support, given them.
    // Under jit, every computation is traced, also of fixed numbers such as
    // the bounds of a DiscreteUniform(0, 3): in these runs, computations that
    // depend on no traced value are done at once, so such bounds are numbers
    var found = false
    while !found do
      DiscreteValues.atCompileTime(firstUnknown(None)) match
        case None =>
          throw IllegalArgumentException(s"Site '${z.name}' is summed out, but the program never samples it.")
        case Some(statement) if statement.site == z =>
          zValues = DiscreteValues.atCompileTime(DiscreteValues.of(z, statement.support))
          found = true
        case Some(statement) => sendAsItIs(statement)
    sendAll(resultTree = None).logWeights

  /** Sends out every site but `z`, and then `z` with its distribution given
    * all of them. Returns the values of all sites.
    */
  def sendSitesAndZ(): Map[SiteDef[?, ?], py.Dynamic] =
    val logWeights = sendSites()
    val site = z.asInstanceOf[SiteDef[Tuple, Any]]
    val values = zValues
    val normalised = logWeights - SumOut.logSumExp(logWeights)
    val posterior = distribution(site)(
      draw = key => values.bracketAccess(Jax.jrandom.categorical(key.jaxKey, logWeights, axis = 0)),
      logP = x => SumOut.logOfValue(values, normalised, TensorTree.tensor[Tuple, Any](using site.labels).toPyTree(x))
    )
    val support = DiscreteValues.supportOf(values, zShape, TensorTree.tensor[Tuple, Any](using site.labels))
    sendAsItIs(SampleStatement(site, posterior, support, None))
    known.toMap

  private def sendAsItIs(statement: SampleStatement[?, ?]): Unit =
    val s = statement.asInstanceOf[SampleStatement[Tuple, Any]]
    known(s.site) = TensorTree.tensor[Tuple, Any](using s.site.labels).toPyTree(outer.sample(s)).as[py.Dynamic]

  /** Sends the site out with its distribution given the sites before it, a
    * mixture over the values of `z`, see [[mixture]]. A site outside the plate
    * of `z` does not depend on `z`, and is sent out as it is.
    */
  protected def send(u: Unknown, out: Out): Unit =
    val site = u.site.asInstanceOf[SiteDef[Tuple, Any]]
    if plate.isDefined && !inPlate(site) then
      val statement = firstUnknown(Some(SiteBySite.first(zValues))).get
      if dependsOnZ(statement) then
        throw IllegalArgumentException(
          s"Site '${site.name}' depends on '${z.name}', which is summed out in every item of plate " +
            s"'${plate.get.path.mkString(".")}'. Only sites of the same item may depend on it."
        )
      sendAsItIs(statement)
    else
      val tree = TensorTree.tensor[Tuple, Any](using site.labels)
      // what all values of z agree on: take the first
      val value =
        if u.observed then Some(tree.fromPyTree(SiteBySite.first(out.observed)))
        else None
      val support = SiteBySite.sameKind(u.support.asInstanceOf[Support[Tuple, Any]], SiteBySite.first(out.bounds), tree)
      sendAsItIs(SampleStatement(site, mixture(site, known.toMap), support, value))

  /** The distribution of `site` given the sites in `before`, with `z` summed
    * out: a mixture of its distributions for the values of `z`, weighted by
    * how well each value explains the sites before it, for each item, if any.
    */
  private def mixture(site: SiteDef[Tuple, Any], before: Map[SiteDef[?, ?], py.Dynamic]): Distribution[Tuple, Any] =
    val tree = TensorTree.tensor[Tuple, Any](using site.labels)
    distribution(site)(
      draw = key =>
        val (kBranch, kDraw) = key.split2()
        val (out, _) = runEntries(before, Target.Draw(site, kDraw.jaxKey))
        val branch = Jax.jrandom.categorical(kBranch.jaxKey, out.logWeights, axis = 0)
        SumOut.pick(out.target, branch)
      ,
      logP = x =>
        val (out, _) = runEntries(before, Target.Score(site, tree.toPyTree(x).as[py.Dynamic]))
        SumOut.logSumExp(out.logWeights + out.target) - SumOut.logSumExp(out.logWeights)
    )

  /** A distribution of `site`, from its draws and its log-density, which is
    * that of each item, if the site is in the plate. It is not the one the
    * model gives the site: `z` is summed out, or drawn given its effects.
    */
  private def distribution(site: SiteDef[Tuple, Any])(
      draw: Random.Key => py.Dynamic,
      logP: Tensor[Tuple, Any] => py.Dynamic
  ): Distribution[Tuple, Any] =
    val tree = TensorTree.tensor[Tuple, Any](using site.labels)
    if inPlate(site) then
      type InPlate = Any *: Tuple
      given Label[Any] = plate.get.axisLabel.asInstanceOf[Label[Any]]
      given Labels[InPlate] = site.labels.asInstanceOf[Labels[InPlate]]
      val d = new PerEntry[Any, Tuple, Any](plate.get, reordered = true):
        def sample(key: Random.Key): Tensor[InPlate, Any] = tree.fromPyTree(draw(key)).asInstanceOf[Tensor[InPlate, Any]]
        def logProbs(x: Tensor[InPlate, Any]): Tensor1[Any, Float32] =
          TensorTree.tensor[Tuple1[Any], Float32].fromPyTree(logP(x.asInstanceOf[Tensor[Tuple, Any]]))
      d.asInstanceOf[Distribution[Tuple, Any]]
    else
      given Labels[Tuple] = site.labels
      new Distribution[Tuple, Any] with MaybeReordered:
        def reordered: Boolean = true
        def sample(key: Random.Key): Tensor[Tuple, Any] = tree.fromPyTree(draw(key))
        def logProb(x: Tensor[Tuple, Any]): Tensor0[LogProb] =
          LogProb(TensorTree.tensor[EmptyTuple, Float32].fromPyTree(logP(x)))

  /** Whether the distribution of the first site without a value, whose
    * statement for one value of `z` is given, depends on `z`: whether its
    * log-density does, at one point. JAX tells what is computed from the
    * values that vmap runs over; the numbers themselves do not matter.
    */
  private def dependsOnZ(statement: SampleStatement[?, ?]): Boolean =
    val s = statement.asInstanceOf[SampleStatement[Tuple, Any]]
    val at = s.value.getOrElse(s.distribution.sample(Random.Key(0)))
    val logP = (zv: Jax.PyDynamic) =>
      OnError.traceStack:
        val here = firstUnknown(Some(zv)).get.asInstanceOf[SampleStatement[Tuple, Any]]
        TensorTree.tensor[EmptyTuple, Float32].toPyTree(here.distribution.logProb(at).asFloat).as[py.Dynamic]
    SumOut.varies(logP, zValues).as[Boolean]

  /** One run of the block, with `z` and the sites sent out so far set to their
    * values: the statement of the first site without a value, which is `z`
    * itself if no value is given for it. Sends nothing out.
    */
  private def firstUnknown(zv: Option[py.Dynamic]): Option[SampleStatement[?, ?]] =
    var found: Option[SampleStatement[?, ?]] = None
    val sampled = mutable.Set.empty[SiteDef[?, ?]]
    val context = new ProbContext:
      def sample[T <: Tuple, V](statement: SampleStatement[T, V]): Tensor[T, V] =
        val site = statement.site
        if !sampled.add(site) then throw sampledTwice(site)
        val value =
          if site == z then zv.map(valueOfZ(site, _))
          else known.get(site).map(TensorTree.tensor[T, V](using site.labels).fromPyTree(_))
        value.getOrElse:
          val v = statement.value.getOrElse(statement.distribution.sample(Random.Key(0)))
          if site == z then checkZ(statement, v)
          if found.isEmpty then found = Some(statement)
          v
    block(using context)
    found

  /** Checks that the statement of `z` can be summed out, and keeps its shape. */
  private def checkZ[T <: Tuple, V](statement: SampleStatement[T, V], value: Tensor[T, V]): Unit =
    if statement.value.isDefined then
      throw IllegalArgumentException(
        s"Site '${z.name}' is summed out, but its value is fixed in the program, e.g. it is observed there. " +
          "Only a site without a value can be summed out."
      )
    if value.shape.dimensions.size != plate.size then
      throw IllegalArgumentException(
        s"Site '${z.name}' is summed out, but it is not scalar (shape ${value.shape}). Only scalar sites " +
          "can be summed out; for one value per item, declare the site in a plate."
      )
    zShape = TensorTree.tensor[T, V](using statement.site.labels).toPyTree(value).as[py.Dynamic].shape

private[marginal] object SumOut:

  /** The plates and chains that `site` is declared in, directly or in a model
    * inside them, the innermost first.
    */
  private def repeatedAround(site: SiteDef[?, ?]): List[RepeatedScope[?]] =
    Iterator
      .iterate(Option(site.scope))(_.flatMap(_.parentScope))
      .takeWhile(_.isDefined)
      .flatten
      .collect { case r: RepeatedScope[?] => r }
      .toList

  private trait Item derives Label

  /** The labels of a vector over the items, where the name does not matter. */
  private val axis: Labels[Tuple1[Any]] = summon[Labels[Tuple1[Item]]].asInstanceOf[Labels[Tuple1[Any]]]

  /** `log sum exp` over the values of `z`, the first axis. */
  private def logSumExp(x: py.Dynamic): py.Dynamic = Jax.jax.scipy.special.logsumexp(x, axis = 0)

  /** The entry of `xs` along the first axis that `branch` gives: one, or one
    * for every item, the second axis.
    */
  private lazy val pick: py.Dynamic = py.eval(
    "lambda xs, branch: xs[branch] if branch.ndim == 0 else " +
      "xs[branch, __import__('jax').numpy.arange(branch.shape[0])]"
  )

  /** The log-weight, in `logP`, of the value `x` among `values`: one, or one
    * for every item.
    */
  private lazy val logOfValue: py.Dynamic = py.eval(
    "lambda values, logP, x: __import__('jax').scipy.special.logsumexp(" +
      "logP, axis=0, b=values.reshape((-1,) + (1,) * x.ndim) == x)"
  )

  /** Whether `f(v)` is computed from `v`, for `v` along the first axis of the
    * values: then vmap cannot give a result without that axis.
    */
  private lazy val varies: py.Dynamic =
    py.exec(
      """def _witdraw_varies(f, values):
        |    import jax
        |    try:
        |        jax.vmap(lambda v: f(v), out_axes=None)(values)
        |        return False
        |    except ValueError as e:
        |        if "out_axes" in str(e):
        |            return True
        |        raise
        |""".stripMargin
    )
    py.eval("_witdraw_varies")
