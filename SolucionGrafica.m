clc; clear; close all;

% Pesos y bias de las 4 neuronas (dos verticales y dos horizontales)
w1 = [1 0; -1 0; 0 -1; 0 1];
b1 = [-85 110 110 -85];

% Neurona final (activa si las 4 neuronas anteriores son 1)
w2 = [1 1 1 1];
b2 = -3.5;

% -------------------------------
%     INGRESO DE POSTURAS
% -------------------------------
numOrig = input("Cuántas posturas originales vas a ingresar (10-50): ");

P_real = zeros(2, numOrig);
clasificacion = zeros(1, numOrig); % 1 = buena, 0 = mala

for i = 1:numOrig
    disp(["Postura " num2str(i)]);
    imu1 = input("   IMU1: ");
    imu2 = input("   IMU2: ");
    P_real(:, i) = [imu1; imu2];

    % Clasificación de la postura ingresada
    a1 = hardlim(w1 * P_real(:, i) + b1');
    a2 = hardlim(w2 * a1 + b2);

    clasificacion(i) = a2; 
end

% -----------------------------------
%     GRAFICAR EL MAPA
% -----------------------------------
figure; hold on; grid on;
title("Clasificación de neurona (fondo verde=bueno, fondo rojo=malo)");
xlabel("IMU1 ()");
ylabel("IMU2 ()");

% Fondo de clasificación SIN puntos (colores suaves)
for i = 50:140
    for j = 50:140
        a1 = hardlim(w1 * [i; j] + b1');
        a2 = hardlim(w2 * a1 + b2);

        if a2 == 1
            plot(i, j, ".", "Color", [0.7 1 0.7]);  % verde pálido
        else
            plot(i, j, ".", "Color", [1 0.7 0.7]);  % rojo pálido
        end
    end
end

% -----------------------------------
%     GRAFICAR PUNTOS INGRESADOS
% -----------------------------------
for k = 1:numOrig
    if clasificacion(k) == 1
        plot(P_real(1, k), P_real(2, k), "go", "MarkerFaceColor","g", "MarkerSize",7);
    else
        plot(P_real(1, k), P_real(2, k), "ro", "MarkerFaceColor","r", "MarkerSize",7);
    end
end

% -----------------------------------
%    MOSTRAR VECTOR DE CLASIFICACIÓN
% -----------------------------------
disp("===========================================");
disp("RESULTADOS DE CLASIFICACIÓN (1=buena, 0=mala)");
disp(clasificacion);
disp("===========================================");