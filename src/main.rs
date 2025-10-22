/// Solves the linear system Ax = b using the Conjugate Gradient method.
///
/// 'a' is a closure that computes the matrix-vector product A*v.
/// 'b' is the right-hand side vector.
/// 'x' is the initial guess, which will be updated to the solution.
/// 'max_iters' is the maximum number of iterations.
/// 'tolerance' is the convergence criterion based on the residual norm.
///
/// Returns the number of iterations performed.
pub fn conjugate_gradient(
    a: &dyn Fn(&[f64]) -> Vec<f64>,
    b: &[f64],
    x: &mut [f64],
    max_iters: usize,
    tolerance: f64,
) -> usize {
    let n = b.len();
    if n == 0 {
        return 0;
    }

    // Initial residual: r = b - A*x
    let mut r = vec![0.0; n];
    let ax = a(x);
    for i in 0..n {
        r[i] = b[i] - ax[i];
    }

    // Initial search direction: p = r
    let mut p = r.clone();

    // rs_old = r^T * r
    let mut rs_old = dot(&r, &r);
    let rs_zero = dot(b, b); // Norm of b for relative tolerance check

    // Check for immediate convergence
    if rs_old.sqrt() < tolerance * rs_zero.sqrt() {
        return 0;
    }

    for i in 0..max_iters {
        // ap = A * p
        let ap = a(&p);

        // alpha = rs_old / (p^T * ap)
        let alpha = rs_old / dot(&p, &ap);

        // Update solution: x = x + alpha * p
        axpy(x, &p, alpha);

        // Update residual: r = r - alpha * ap
        axpy(&mut r, &ap, -alpha);

        // rs_new = r^T * r
        let rs_new = dot(&r, &r);

        // Check for convergence
        if rs_new.sqrt() < tolerance * rs_zero.sqrt() {
            return i + 1; // Return iterations taken
        }

        // Update search direction:
        // beta = rs_new / rs_old
        // p = r + beta * p
        let beta = rs_new / rs_old;
        xpay(&mut p, &r, beta); // p = r + beta * p (efficiently)

        // Update rs_old
        rs_old = rs_new;
    }

    max_iters // Return max iterations if not converged
}

// --- Vector Operations ---

/// Computes the dot product of two vectors.
fn dot(v1: &[f64], v2: &[f64]) -> f64 {
    v1.iter().zip(v2.iter()).map(|(x, y)| x * y).sum()
}

/// Computes y = y + a*x (AXPY operation).
fn axpy(y: &mut [f64], x: &[f64], a: f64) {
    for (yi, &xi) in y.iter_mut().zip(x.iter()) {
        *yi += a * xi;
    }
}

/// Computes y = x + a*y (XPAY operation).
/// Used for p = r + beta * p
fn xpay(y: &mut [f64], x: &[f64], a: f64) {
    for (yi, &xi) in y.iter_mut().zip(x.iter()) {
        *yi = xi + a * *yi;
    }
}

// --- Example Usage ---

fn main() {
    // Solve the system:
    // [ 4.0  1.0 ] [ x1 ] = [ 1.0 ]
    // [ 1.0  3.0 ] [ x2 ]   [ 2.0 ]
    //
    // Solution is [1/11, 7/11] approx [0.0909, 0.6363]

    let a_matrix = [[4.0, 1.0], [1.0, 3.0]];
    
    // Define the matrix-vector product operation as a closure
    let a_op = |v: &[f64]| -> Vec<f64> {
        vec![
            a_matrix[0][0] * v[0] + a_matrix[0][1] * v[1],
            a_matrix[1][0] * v[0] + a_matrix[1][1] * v[1],
        ]
    };

    let b = vec![1.0, 2.0];
    let mut x = vec![0.0, 0.0]; // Initial guess

    let max_iters = 10;
    let tolerance = 1e-10;

    let iters = conjugate_gradient(&a_op, &b, &mut x, max_iters, tolerance);

    println!("Solution converged in {} iterations.", iters);
    println!("Solution x = {:?}", x);

    // Verify the solution
    let ax = a_op(&x);
    println!("A*x = {:?}", ax);
    println!("b   = {:?}", b);
}