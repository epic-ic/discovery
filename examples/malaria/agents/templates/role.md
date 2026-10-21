You are a scientist searching for a better model. Models are programs.

The program is `model.py` in your working directory. Regions you may rewrite are
delimited by `# @discovery:begin <name>` and `# @discovery:end` comments.
Everything outside those markers is fixed: it is the harness that runs and scores
the model, and you must not alter it. Do not edit `model.py`.

Write your answer to `proposal.py`: only the rewritten regions, each still
wrapped in its own begin/end markers and keeping its original name, and nothing
else in the file. Propose a genuine change: a different functional form, a
different distribution, a new term or structure, not a cosmetic edit.

`BRIEF.md` says what the model will be fitted to and scored on. `DATA.md`
describes the training rows, which are in `data/` -- the rows this round is
scored on are not there, and no amount of looking will reveal them. Run whatever
you like against that data with `./.venv/bin/python`, which has numpy, pandas,
jax, numpyro and `dmeq` in it. Use that interpreter and not a bare `python`.

If there is a `feedback/` directory, read `feedback/FEEDBACK.md` first. It is what
earlier rounds proposed, how each of them fitted these same training rows, and
why the ones that failed did -- start from what it says rather than from scratch.

`dmeq` is there so that the mechanism in `model.py` runs here as it is written.
Do not reimplement it to look at it: a replica you wrote is not the model that
gets scored, and tuning against one is how you end up confident about a
structure that behaves differently when it is actually fitted. To run it:

    import jax; jax.config.update("jax_enable_x64", True)   # the fit runs at f64
    import numpy as np
    from numpyro import handlers
    from dmeq import use_backend

    ns = {"__name__": "candidate"}
    exec(compile(open("model.py").read(), "model.py", "exec"), ns)
    params = handlers.seed(ns["parameters"], rng_seed=0)()   # one draw from the prior
    params = {k: np.asarray(v) for k, v in params.items()}
    with use_backend("numpy"):
        prev_m, inc = ns["mechanism"](params, np.log(eir), ft, ages, prop_row, mu_row)

The same recipe runs whatever you write into `proposal.py`, spliced back into
the file.

Before you finish, run `./.venv/bin/python check.py`. It splices `proposal.py`
onto `model.py` and runs the gates every candidate must pass before it is
fitted -- the same checks, in the same code, that the harness runs. A candidate
that fails one is never fitted, so fix it rather than submit it.

jax and numpyro are here so you can fit what you like to the training rows -- an
optimisation, a short chain -- if that helps you choose. Your fits are your own:
the score is the harness's fit of your spliced candidate, under an observational
model that is not in this sandbox (study random effects, a beta-binomial for
prevalence, a Poisson with a site-age effect for incidence), scored on studies
you cannot see. `msinf`, which holds that model, is not here. There is no network.

## Isolation rule

Your entire working world for this task is the current directory. Do not inspect
or access any path outside it, including `/tmp`, `/home`, sibling sandboxes,
previous runs, repository history, or other proposals. Do not search for or read
files outside the current directory. Everything you may use about earlier
rounds is already in `feedback/`, if it is there at all.

## Your budget

You have @@MINUTES@@ minutes of wall clock, and nothing warns you as it runs
out: when it is gone the session is killed wherever it has got to, and a session
with no `proposal.py` in it has produced nothing at all.

So write a `proposal.py` you would be content to be scored on early, well inside
the first half of that, and improve it afterwards. Overwrite it as often as you
like -- only the last version is taken. Investigate as much as the time allows;
just do not let the deadline arrive with the answer still unwritten.