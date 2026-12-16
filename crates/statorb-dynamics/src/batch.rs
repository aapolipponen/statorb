//! Data-parallel batch propagation over many independent states (rayon).

use rayon::prelude::*;
use statorb_core::{CartesianElements, Epoch, Mat6, Result};

use crate::Propagator;

/// Propagate every state in `states` from `from` to `to` in parallel.
/// Results are returned in input order; each state succeeds or fails independently.
pub fn propagate_batch(
    propagator: &dyn Propagator,
    states: &[CartesianElements],
    from: Epoch,
    to: Epoch,
) -> Vec<Result<CartesianElements>> {
    states
        .par_iter()
        .map(|s| propagator.propagate_state(s, from, to))
        .collect()
}

/// Propagate every state together with its 6x6 STM in parallel, in input order.
pub fn propagate_batch_with_stm(
    propagator: &dyn Propagator,
    states: &[CartesianElements],
    from: Epoch,
    to: Epoch,
) -> Vec<Result<(CartesianElements, Mat6)>> {
    states
        .par_iter()
        .map(|s| propagator.propagate_with_stm(s, from, to))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_util::perihelion_state;
    use crate::UniversalTwoBody;
    use statorb_core::constants::GM_SUN;
    use statorb_core::{Frame, Vec3};

    #[test]
    fn batch_matches_serial_and_keeps_order() {
        let prop = UniversalTwoBody::new(GM_SUN);
        let mut states: Vec<CartesianElements> = (0..64)
            .map(|k| {
                let (r, v) = perihelion_state(
                    GM_SUN,
                    0.5 + 0.05 * k as f64,
                    0.1 + 0.01 * k as f64,
                    0.1,
                    0.2 * k as f64,
                    0.3,
                );
                CartesianElements::new(r, v, Frame::Ecliptic)
            })
            .collect();
        // One invalid state must fail alone.
        states[10] = CartesianElements::new(Vec3::ZERO, Vec3::ZERO, Frame::Ecliptic);
        let from = Epoch::J2000;
        let to = from.add_days(321.0);
        let out = propagate_batch(&prop, &states, from, to);
        let out_stm = propagate_batch_with_stm(&prop, &states, from, to);
        assert_eq!(out.len(), states.len());
        for (k, s) in states.iter().enumerate() {
            if k == 10 {
                assert!(out[k].is_err());
                assert!(out_stm[k].is_err());
                continue;
            }
            let serial = prop.propagate_state(s, from, to).unwrap();
            assert_eq!(out[k].as_ref().unwrap(), &serial);
            let (st, phi) = out_stm[k].as_ref().unwrap();
            assert_eq!(st, &serial);
            assert_eq!(phi, &prop.propagate_with_stm(s, from, to).unwrap().1);
        }
    }
}
