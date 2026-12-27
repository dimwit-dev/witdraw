package witdraw
package marginal

import dimwit.*
import witdraw.repeat.{ItemContext, ItemTransform, ItemTransforms, Plate}
import scala.collection.mutable

/** Runs `model` with the given discrete sites summed out: the model's
  * distribution becomes the marginal distribution of its other sites, e.g.
  * `p(theta, x) = sum_z p(theta, z, x)`. Inference needs to know nothing:
  * [[witdraw.inference.Latent]] finds the other sites, and NUTS, MAP or Laplace work on the
  * posterior `p(theta | x)`.
  * {{{
  * val posterior = Latent.discover:
  *   marginalize(SwitchPoint):
  *     observe(Disasters := counts)(model(years))
  * }}}
  *
  * The model's result still holds the sites summed out: each is drawn from its
  * exact conditional posterior given the other sites, `p(z | theta, x)`. So the
  * samples of a chain hold draws of the joint posterior,
  * `p(theta, z | x) = p(theta | x) p(z | theta, x)`, and a forward run draws
  * from the model as before.
  *
  * A site summed out must have finitely many values, which must not depend on
  * the other sites: a `DiscreteUniform` with fixed bounds, a `Categorical` or a
  * `Bernoulli`. Outside plates, it must be scalar, and every log-density
  * evaluation runs the model once for each of its values, or each combination
  * of values of several sites. A site of a [[witdraw.repeat.Plate]] is summed out in every
  * item, from its value in one item: N items with K values each cost K runs,
  * not K^N, as the items are independent.
  *
  * The model can still be conditioned on a site summed out from outside, e.g.
  * a model that sums out its own site, used with that site observed. An
  * observation outside the block wins: the site is then observed, not summed
  * out.
  * {{{
  * observe(SwitchPoint := Tensor0(40)):
  *   marginalize(SwitchPoint)(model)     // SwitchPoint is observed
  * }}}
  *
  * It is an error to give a site twice, a site the model never samples, or a
  * site observed inside the block, which contradicts summing it out. A value
  * summed out in a plate must stay in its item: e.g. the label of a data point
  * is used for that data point only.
  */
def marginalize[A](sites: SiteDef[?, ?]*)(model: ProbProg[A])(using outer: ProbContext): A =
  for (site, n) <- sites.groupMapReduce(identity)(_ => 1)(_ + _) if n > 1 do
    throw IllegalArgumentException(s"Site '${site.name}' is marginalized more than once in the same marginalize.")
  val (inPlates, outsidePlates) = sites.partition(plateOf(_).isDefined)
  val asked = mutable.Set.empty[SiteDef[?, ?]]

  // statements pass as they are; a site of a plate is summed out in the code
  // of every item, which the plate asks for
  val handler = new Handler(outer):
    def sample[T <: Tuple, V](statement: SampleStatement[T, V]): Tensor[T, V] = outer.sample(statement)

    override def ask[R](query: Query[R]): R = query match
      case ItemTransforms(plate) =>
        val mine = inPlates.filter(plateOf(_).exists(_ eq plate))
        asked ++= mine
        outer.ask(query) ++ mine.map(z =>
          new ItemTransform:
            def apply[B](body: ItemContext ?=> B): ItemContext ?=> B = SumOut.inItem(z)(body)
        )
      case _ => outer.ask(query)

  val result = outsidePlates.foldRight[ProbProg[A]](model)((z, m) => sumOut(z)(m))(using handler)
  for site <- inPlates if !asked.contains(site) do
    throw IllegalArgumentException(
      s"Site '${site.name}' is marginalized, but the model never repeats its plate " +
        s"'${plateOf(site).get.path.mkString(".")}'."
    )
  result

/** The plate `site` is declared in, directly or in a model inside it. */
private def plateOf(site: SiteDef[?, ?]): Option[Plate[?]] =
  Iterator
    .iterate(Option(site.scope))(_.flatMap(_.parentScope))
    .takeWhile(_.isDefined)
    .flatten
    .collectFirst { case p: Plate[?] => p }
