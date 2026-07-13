clc; clear;

% Pesos y bias de las 4 neuronas
w1 = [1 0; -1 0; 0 -1; 0 1];
b1 = [-85 110 110 -85];

% Neurona final
w2 = [1 1 1 1];
b2 = -3.5;

numOrig = input("Cuántas posturas originales vas a ingresar: ");

P_real = zeros(2, numOrig);
clasificacion = zeros(1, numOrig);

for i = 1:numOrig
    disp(["Postura " num2str(i)]);
    imu1 = input("   IMU1: ");
    imu2 = input("   IMU2: ");

    P_real(:, i) = [imu1; imu2];

    % -------------------------------
    % REEMPLAZO DE HARDLIM EN LABVIEW
    % -------------------------------

    % n1 = w1 * p + b1'
    n1 = w1 * P_real(:, i) + b1';

    % a1 = hardlim(n1) ---> a1 = (n1 >= 0)
    a1 = (n1 >= 0);

    % n2 = w2 * a1 + b2
    n2 = w2 * a1 + b2;

    % a2 = hardlim(n2) ---> a2 = (n2 >= 0)
    a2 = (n2 >= 0);

    clasificacion(i) = a2;
end

% Mostrar resultado final
disp(" ");
disp("VECTOR DE CLASIFICACIÓN (1=buena, 0=mala):");
disp(clasificacion);