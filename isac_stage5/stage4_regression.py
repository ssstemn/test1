"""Regenerate the 0%-dedicated-sensing slice of Stage 4 using its historical source."""
import argparse
from pathlib import Path
import sys

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage4", type=Path, default=Path(__file__).resolve().parents[1]/"isac_stage4")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.stage4.resolve()))
    import run
    # The regression artifacts go to an explicitly selected directory.
    args.output.mkdir(parents=True, exist_ok=True)
    run.O = args.output
    import constraint_effect
    import service

    archive = {}
    for rcs, correct, rmse in [(.1, .9333333333333333, 7.752418977325722), (1., 1., 0.)]:
        train, test, entries = run.calibrate(0., rcs)
        archive.update({f"{rcs}_0.0_0": train, f"{rcs}_0.0_1": test})
        accuracy = np.mean([x["position_correct"] for x in entries])
        position_rmse = np.sqrt(np.mean([x["position_mse"] for x in entries]))
        np.testing.assert_allclose([accuracy, position_rmse], [correct, rmse], rtol=5e-6, atol=1e-8)
        print(f"RCS {rcs:g} m^2: accuracy={accuracy:.8f}, position RMSE={position_rmse:.8f} m")
    np.savez_compressed(args.output/"observations.npz", **archive)
    constraint_effect.main()
    service.main()


if __name__ == "__main__":
    main()
