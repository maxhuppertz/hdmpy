import numpy as np

from hdmpy import rlasso


def test_rlasso_basic_flow_homoskedastic():
    rng = np.random.default_rng(2)
    n, p = 80, 10
    X = rng.normal(size=(n, p)).astype(np.float32)
    beta = np.zeros((p, 1)); beta[0, 0] = 1.5
    y = (X @ beta).ravel() + rng.normal(size=n) * 0.1

    model = rlasso(X, y, post=True, homoskedastic=True, X_dependent_lambda=False,
                   numSim=500, numIter=5, par=False, fix_seed=True)

    est = model.est
    assert isinstance(est, dict)
    assert 'coefficients' in est and 'lambda' in est and 'residuals' in est
    # shape checks
    assert est['beta'].shape[0] == p
    assert est['residuals'].shape[0] == n



def test_rlasso_default_c_without_post():
    # As in R's hdm, post=False uses c = 0.5 by default (c = 1.1 with
    # post=True), whatever the penalty options. lambda0 is proportional to c.
    rng = np.random.default_rng(7)
    n, p = 200, 10
    X = rng.normal(size=(n, p))
    y = X[:, 0] + rng.normal(size=n)

    for opts in [dict(homoskedastic=False), dict(homoskedastic=True),
                 dict(homoskedastic=False, X_dependent_lambda=True, numSim=500)]:
        lam_post = rlasso(X, y, post=True, **opts).est['lambda0']
        lam_lasso = rlasso(X, y, post=False, **opts).est['lambda0']
        assert np.allclose(np.ravel(lam_lasso), np.ravel(lam_post) * 0.5 / 1.1)

    # an explicit c is kept
    lam = rlasso(X, y, post=False, homoskedastic=True, c=1.1).est['lambda0']
    assert np.allclose(np.ravel(lam), np.ravel(rlasso(X, y, post=True, homoskedastic=True).est['lambda0']))
