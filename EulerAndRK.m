%% Advanced Simulation Methods for ODEs - Assignment 2
% Light transmission in optical fibres
% Authors: Wojtkowski, M. & Fink, L-P.

% Setup + initial conditions
%%%%

n0 = 1.4;
kappa = sqrt(n0^2 - 1);
z_end = 40;
h = 0.1; % for visual plots
z = 0:h:z_end;
c1 = 0.1; c2 = 0.05;
y0 = [c1; c2];

H_const = -sqrt(n0^2 - kappa^2*c1^2 - c2^2); 
omega = kappa/H_const; % oscillation freq.

%%%%

y_se = zeros(2, length(z)); % Symplectic Euler
y_rk = zeros(2, length(z)); % implicit 2nd order R-K
y_se(:,1) = y0;
y_rk(:,1) = y0;

tol = 1e-12; % tolerance for the solvers
max_iter = 100; % max # of iterations (no diff past 100)

    % Symplectic Euler (via Newton iteration - directly from the book)
    % system used: p_next = p_n + h * (kappa^2 * q_n / H)
    %         q_next = q_n - h * (p_next / H)
for n = 1:length(z)-1
    q_n = y_se(1,n); p_n = y_se(2,n);
    p_guess = p_n; % initial guess
    for i = 1:max_iter
        f = p_guess - p_n - h * (kappa^2 * q_n / H_const);
        df = 1; % derivative of f with regard to p_guess
        p_guess = p_guess - f/df;
        if abs(f) < tol, break; end
    end
    p_next = p_guess;
    q_next = q_n - h * (p_next / H_const);
    y_se(:, n+1) = [q_next; p_next];
    
    % Implicit RK2 (via F-point iteration)
    % w/ G-L Butcher tableau. 
    A_butcher = [1/4, 1/4 - sqrt(3)/6; 1/4 + sqrt(3)/6, 1/4];
    b_butcher = [1/2, 1/2];
    
    y_curr = y_rk(:,n);
    k1 = [0;0]; k2 = [0;0]; % initial guesses for stages
    
    for i = 1:max_iter
        k1_old = k1; k2_old = k2;
        % computing derivatives at stages
        state1 = y_curr + h * (A_butcher(1,1)*k1 + A_butcher(1,2)*k2);
        state2 = y_curr + h * (A_butcher(2,1)*k1 + A_butcher(2,2)*k2);
        
        k1 = [ -state1(2)/H_const ; kappa^2*state1(1)/H_const ];
        k2 = [ -state2(2)/H_const ; kappa^2*state2(1)/H_const ];
        
        if norm([k1;k2] - [k1_old;k2_old]) < tol, break; end
    end
    y_rk(:, n+1) = y_curr + h * (b_butcher(1)*k1 + b_butcher(2)*k2);
end

% y solution for plotting comparison to follow
y_exact = zeros(2, length(z));
for n = 1:length(z)
    Y_z = [cos(z(n)*omega), -1/kappa*sin(z(n)*omega); ...
           kappa*sin(z(n)*omega), cos(z(n)*omega)];
    y_exact(:, n) = Y_z * y0;
end

%% Hamiltonian conservation check 
% H(q,p) = -sqrt(n0^2 - kappa^2*q^2 - p^2)

H_exact = H_const * ones(size(z));
H_se_vals = -sqrt(n0^2 - kappa^2*y_se(1,:).^2 - y_se(2,:).^2);
H_rk_vals = -sqrt(n0^2 - kappa^2*y_rk(1,:).^2 - y_rk(2,:).^2);

%% Visualization

% Plot of q(z) and p(z) vs z
figure('Name', 'Ray Trajectories');
subplot(2,1,1);
plot(z, y_se(1,:), 'b--', z, y_rk(1,:), 'r', z, y_exact(1,:), 'k:');
ylabel('q(z)'); legend('Symp. Euler', 'IRK2', 'Exact'); grid on;
title('Ray position q(z) and momentum p(z)');

subplot(2,1,2);
plot(z, y_se(2,:), 'b--', z, y_rk(2,:), 'r', z, y_exact(2,:), 'k:');
ylabel('p(z)'); xlabel('z'); grid on;

% Plot of orbit in phase space
figure('Name', 'Orbit in phase space.');
plot(y_se(1,:), y_se(2,:), 'b--', y_rk(1,:), y_rk(2,:), 'r');
hold on; axis equal; grid on;
xlabel('q'); ylabel('p'); title('Orbit in Phase Space (Ellipse)');
legend('Symp. Euler', 'IRK2');

% Hamiltonian Conservation
figure('Name', 'Hamiltonian Error - conservation check');
plot(z, abs(H_se_vals - H_const), 'b', z, abs(H_rk_vals - H_const), 'r');
set(gca, 'YScale', 'log'); grid on;
ylabel('|H(z) - H(0)|'); xlabel('z');
title('Hamiltonian Conservation Error'); legend('Symp. Euler', 'IRK2');

% Lastly, the convergence plot
h_vals = logspace(-1, -3, 6);
err_se = zeros(size(h_vals)); err_rk = zeros(size(h_vals));

for i = 1:length(h_vals)
    hi = h_vals(i);
    zi = 0:hi:z_end;
    y_temp_se = y0; y_temp_rk = y0;
    
    for n = 1:length(zi)-1
        % SE step
        p_next = y_temp_se(2) + hi * (kappa^2 * y_temp_se(1) / H_const);
        q_next = y_temp_se(1) - hi * (p_next / H_const);
        y_temp_se = [q_next; p_next];
        
        % RK-2 step 
        M = eye(4) - hi * kron(A_butcher, (1/H_const)*[0 -1; kappa^2 0]);
        rhs = [(1/H_const)*[0 -1; kappa^2 0]*y_temp_rk; (1/H_const)*[0 -1; kappa^2 0]*y_temp_rk];
        K = M\rhs;
        y_temp_rk = y_temp_rk + hi * (b_butcher(1)*K(1:2) + b_butcher(2)*K(3:4));
    end
    
    % Exact at final point
    Y_end = [cos(z_end*omega), -1/kappa*sin(z_end*omega); kappa*sin(z_end*omega), cos(z_end*omega)];
    y_final_exact = Y_end * y0;
    
    err_se(i) = norm(y_temp_se - y_final_exact);
    err_rk(i) = norm(y_temp_rk - y_final_exact);
end

figure('Name', 'Global Discretization Error (as func. of h)');
loglog(h_vals, err_se, 'bo-', h_vals, err_rk, 'rs-'); hold on;
loglog(h_vals, h_vals, 'k:', h_vals, h_vals.^4, 'k--');
xlabel('h'); ylabel('Global Error at z_{end}'); grid on;
legend('Symp. Euler', 'IRK2', 'O(h^1)', 'O(h^4)');
title('Global Discretization Error');

% 10 Rays Plot
figure('Name', '10 Different Rays');
p0 = 0;
c1_vals = linspace(0.05, 0.35, 10);
hold on;
for i = 1:10
    yi0 = [c1_vals(i); p0];
    Hi = -sqrt(n0^2 - kappa^2*yi0(1)^2 - yi0(2)^2);
    zi = linspace(0, z_end, 500);
    qi = yi0(1)*cos(zi*(kappa/Hi)) - (yi0(2)/(kappa))*sin(zi*(kappa/Hi));
    plot(zi, qi);
end
xlabel('z'); ylabel('q(z)'); title('Propagation of 10 different rays starting from p(0)=0');
grid on;