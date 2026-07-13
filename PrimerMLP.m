clc; clear all; close all;

%% -----------------------------
% Parámetros
%% -----------------------------
H = 15;                % neuronas capa oculta
epochs = 1000;         % épocas por red
alpha = 0.05;          % tasa aprendizaje
numOrig = input("Cuántas posturas originales vas a ingresar (ej. 10..50): ");

%% -----------------------------
% Leemos las posturas originales
%% -----------------------------
P_orig = zeros(2, numOrig);
T_orig = zeros(2, numOrig);

fprintf('\nIntroduce tus posturas (IMU1, IMU2 en grados). Rango "bueno" = [85,110]\n');
for i = 1:numOrig
    fprintf('Postura %d:\n', i);
    a1 = input('  IMU1 (grados): ');
    a2 = input('  IMU2 (grados): ');
    P_orig(:,i) = [a1; a2];
    T_orig(1,i) = (a1 >= 85 && a1 <= 110);
    T_orig(2,i) = (a2 >= 85 && a2 <= 110);
end

%% -----------------------------
% Datos sintéticos
%% -----------------------------
synth_total = 2000;
%rng(0);

synth_imu1 = 30 + (170-30).*rand(synth_total,1);
synth_imu2 = 30 + (170-30).*rand(synth_total,1);
P_synth = [synth_imu1, synth_imu2]';

T_synth = zeros(2, synth_total);
T_synth(1,:) = (P_synth(1,:) >= 85 & P_synth(1,:) <= 110);
T_synth(2,:) = (P_synth(2,:) >= 85 & P_synth(2,:) <= 110);

P_all = [P_orig, P_synth];
T_all = [T_orig, T_synth];
N_all = size(P_all,2);

rep_factor = 5;
P_extra = repmat(P_orig,1,rep_factor-1);
T_extra = repmat(T_orig,1,rep_factor-1);
P_all = [P_all, P_extra];
T_all = [T_all, T_extra];
N_all = size(P_all,2);

% Normalizar
P_all_norm = P_all / 180;

%% -----------------------------
% Inicialización pesos
%% -----------------------------
W1_A = rand(H,2) - 0.5; b1_A = rand(H,1) - 0.5;
W2_A = rand(1,H) - 0.5; b2_A = rand(1,1) - 0.5;

W1_B = rand(H,2) - 0.5; b1_B = rand(H,1) - 0.5;
W2_B = rand(1,H) - 0.5; b2_B = rand(1,1) - 0.5;

% --- CORRECCIÓN PARA MATHSCRIPT RT ---
% Ya NO usamos @(x) ni funciones anónimas
% Simplemente usaremos:
%   s = 1 ./ (1 + exp(-x))           sigmoid
%   ds = s .* (1 - s)                dsigmoid
% -------------------------------------------------------------------------

E_A = zeros(1, epochs);
E_B = zeros(1, epochs);

%% -----------------------------
% Entrenamiento
%% -----------------------------
for ep = 1:epochs
    errA = 0;
    errB = 0;
    idx = randperm(N_all);

    for k = 1:N_all
        j = idx(k);
        p = P_all_norm(:, j);

        tA = T_all(1,j);
        tB = T_all(2,j);

        % ----- Red A -----
        n1A = W1_A * p + b1_A;
        a1A = 1 ./ (1 + exp(-n1A));                % sigmoid
        n2A = W2_A * a1A + b2_A;
        a2A = 1 ./ (1 + exp(-n2A));                % sigmoid

        eA = tA - a2A;
        errA = errA + eA.^2;

        d2A = eA .* (a2A .* (1 - a2A));            % dsigmoid
        d1A = (W2_A' * d2A) .* (a1A .* (1 - a1A)); % dsigmoid

        W2_A = W2_A + alpha * d2A * a1A';
        b2_A = b2_A + alpha * d2A;
        W1_A = W1_A + alpha * d1A * p';
        b1_A = b1_A + alpha * d1A;

        % ----- Red B -----
        n1B = W1_B * p + b1_B;
        a1B = 1 ./ (1 + exp(-n1B));
        n2B = W2_B * a1B + b2_B;
        a2B = 1 ./ (1 + exp(-n2B));

        eB = tB - a2B;
        errB = errB + eB.^2;

        d2B = eB .* (a2B .* (1 - a2B));
        d1B = (W2_B' * d2B) .* (a1B .* (1 - a1B));

        W2_B = W2_B + alpha * d2B * a1B';
        b2_B = b2_B + alpha * d2B;
        W1_B = W1_B + alpha * d1B * p';
        b1_B = b1_B + alpha * d1B;
    end

    E_A(ep) = errA / N_all;
    E_B(ep) = errB / N_all;
end

%% -----------------------------
% Evaluación
%% -----------------------------
P_orig_norm = P_orig / 180;
predA = zeros(1, numOrig);
predB = zeros(1, numOrig);

for i = 1:numOrig
    p = P_orig_norm(:,i);

    a1 = 1 ./ (1 + exp(-(W1_A*p + b1_A)));
    a2 = 1 ./ (1 + exp(-(W2_A*a1 + b2_A)));
    predA(i) = a2;

    b1v = 1 ./ (1 + exp(-(W1_B*p + b1_B)));
    b2v = 1 ./ (1 + exp(-(W2_B*b1v + b2_B)));
    predB(i) = b2v;
end

fprintf('\nPredicciones (probabilidades) para las muestras originales:\n');
for i = 1:numOrig
    fprintf('Post %2d: IMU1_prob=%.3f (label=%d), IMU2_prob=%.3f (label=%d)\n',...
        i, predA(i), T_orig(1,i), predB(i), T_orig(2,i));
end

%% -----------------------------
% Clasificación final
%% -----------------------------
clasificacion = zeros(1, numOrig);
for i = 1:numOrig
    if predA(i) >= 0.5 && predB(i) >= 0.5
        clasificacion(i) = 1;
    else
        clasificacion(i) = 0;
    end
end

fprintf('\nClasificación final (1 = buena, 0 = mala):\n');
disp(clasificacion);

%% -----------------------------
% Gráficas
%% -----------------------------
figure; hold on; grid on;
title('Posturas + fronteras: IMU1(azul), IMU2(rojo), combinada(negra)');
xlabel('IMU1 (grados)'); ylabel('IMU2 (grados)');

for i = 1:numOrig
    if T_orig(1,i)==1 && T_orig(2,i)==1
        plot(P_orig(1,i), P_orig(2,i), 'go', 'MarkerFaceColor','g');
    else
        plot(P_orig(1,i), P_orig(2,i), 'ro', 'MarkerFaceColor','r');
    end
end

[xg, yg] = meshgrid(60:1:130, 60:1:130);
GP = [xg(:)'; yg(:)'];
GPn = GP / 180;

Z_A = zeros(1, size(GPn,2));
Z_B = zeros(1, size(GPn,2));

for k = 1:size(GPn,2)
    p = GPn(:,k);

    a1 = 1 ./ (1 + exp(-(W1_A*p + b1_A)));
    a2 = 1 ./ (1 + exp(-(W2_A*a1 + b2_A)));
    Z_A(k) = a2;

    b1v = 1 ./ (1 + exp(-(W1_B*p + b1_B)));
    b2v = 1 ./ (1 + exp(-(W2_B*b1v + b2_B)));
    Z_B(k) = b2v;
end

Z_A = reshape(Z_A, size(xg));
Z_B = reshape(Z_B, size(xg));

contour(xg, yg, Z_A, [0.5 0.5], 'b', 'LineWidth', 2);
contour(xg, yg, Z_B, [0.5 0.5], 'r', 'LineWidth', 2);

Zmin = min(Z_A, Z_B);
contour(xg, yg, Zmin, [0.5 0.5], 'k', 'LineWidth', 2);

legend('Postura buena','Postura mala', 'Frontera IMU1','Frontera IMU2','Combinada');