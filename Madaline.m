clc; clear; close all;

%% ==========================================
% 1. INGRESO DE POSTURAS ORIGINALES
%% ==========================================
numOrig = input("Cuántas posturas originales vas a ingresar (10-50): ");

P_real = zeros(2, numOrig);

for i = 1:numOrig
    fprintf("Postura %d:\n", i);
    imu1 = input("   IMU1: ");
    imu2 = input("   IMU2: ");
    P_real(:, i) = [imu1; imu2];
end

%% ==========================================
% 2. GENERACIÓN DE DATOS SINTÉTICOS
%% ==========================================
numSint = 2000;
tol = 5;

P_sint = zeros(2, numSint);
T_sint = zeros(1, numSint);

for j = 1:numSint
    idx = floor(rand * numOrig) + 1;
    p1 = P_real(1, idx) + randn * tol;
    p2 = P_real(2, idx) + randn * tol;

    P_sint(:, j) = [p1; p2];

    if (p1>=85 && p1<=110 && p2>=85 && p2<=110)
        T_sint(j) = 1;
    else
        T_sint(j) = -1;
    end
end

%% ==========================================
% 3. DATASET FINAL
%% ==========================================
T_real = zeros(1,numOrig);

for k = 1:numOrig
    if (P_real(1,k)>=85 && P_real(2,k)>=85 && ...
        P_real(1,k)<=110 && P_real(2,k)<=110)
        T_real(k) = 1;
    else
        T_real(k) = -1;
    end
end

P = [P_real P_sint];
T = [T_real T_sint];

[m,n] = size(P);

%% ==========================================
% 4. NORMALIZACIÓN MANUAL
%% ==========================================
Pmin = min(P')';
Pmax = max(P')';

Pn = zeros(size(P));

for i = 1:n
    Pn(:,i) = (P(:,i) - Pmin) ./ (Pmax - Pmin);
end

%% ==========================================
% 5. CREACIÓN MADALINE (60 ADALINES)
%% ==========================================
M = 60;
alfa = 0.01;
epocas = 300;

W = (rand(M,2) - 0.5) * 0.2;
b = (rand(M,1) - 0.5) * 0.2;

err = zeros(1,epocas);

%% ==========================================
% 6. ENTRENAMIENTO MADALINE (LMS)
%% ==========================================
for ep = 1:epocas
    mse_ep = 0;

    for i = 1:n
        x = Pn(:,i);

        y = W * x + b;
        y_final = sum(y);

        if y_final >= 0
            a = 1;
        else
            a = -1;
        end

        e = T(i) - a;
        mse_ep = mse_ep + e^2;

        for k = 1:M
            W(k,:) = W(k,:) + alfa * (T(i) - y(k)) * x';
            b(k)   = b(k)   + alfa * (T(i) - y(k));
        end
    end

    err(ep) = mse_ep / n;
end

%% ==========================================
% 7. GRAFICA FRONTIERA DE DECISIÓN
%% ==========================================
figure; hold on; grid on;
title("MADALINE – Frontera de decisión");
xlabel("IMU1");
ylabel("IMU2");

% puntos sintéticos
plot(P_sint(1, T_sint==1), P_sint(2, T_sint==1),'g.');
plot(P_sint(1, T_sint==-1), P_sint(2, T_sint==-1),'r.');

% malla
x = 60:1:140;
y = 60:1:140;
[X, Y] = meshgrid(x, y);

Z = zeros(size(X));

for i = 1:numel(X)
    px = X(i);
    py = Y(i);

    % normalizar igual
    xn = zeros(2,1);
    xn(1) = (px - Pmin(1)) / (Pmax(1) - Pmin(1));
    xn(2) = (py - Pmin(2)) / (Pmax(2) - Pmin(2));

    yk = W * xn + b;
    f = sum(yk);

    if f >= 0
        Z(i) = 1;
    else
        Z(i) = -1;
    end
end

contour(X, Y, Z, [0 0], 'k', 'LineWidth', 2);

legend("Buena","Mala","Frontera");

%% ==========================================
% 7b. FRONTERA DE DECISIÓN CON PUNTOS REALES
%% ==========================================
figure; hold on; grid on;
title("MADALINE – Frontera con Posturas Reales");
xlabel("IMU1");
ylabel("IMU2");

% Rango de la malla
x = 60:1:140;
y = 60:1:140;
[Xr, Yr] = meshgrid(x, y);

Zr = zeros(size(Xr));

for i = 1:numel(Xr)

    px = Xr(i);
    py = Yr(i);

    % normalizar igual que antes
    xn = zeros(2,1);
    xn(1) = (px - Pmin(1)) / (Pmax(1) - Pmin(1));
    xn(2) = (py - Pmin(2)) / (Pmax(2) - Pmin(2));

    yk = W * xn + b;
    f = sum(yk);

    if f >= 0
        Zr(i) = 1;
    else
        Zr(i) = -1;
    end
end

% Contorno de la frontera
contour(Xr, Yr, Zr, [0 0], 'k', 'LineWidth', 2);

% Ploteo de puntos reales
plot(P_real(1, T_real==1), P_real(2, T_real==1), 'go', 'MarkerFaceColor','g');
plot(P_real(1, T_real==-1), P_real(2, T_real==-1), 'ro', 'MarkerFaceColor','r');

legend("Frontera de decisión","Buenas","Malas");

%% ==========================================
% 8. CLASIFICACIÓN FINAL
%% ==========================================
clasificacion_final = zeros(1, numOrig);

for i = 1:numOrig
    xn = (P_real(:,i) - Pmin) ./ (Pmax - Pmin);

    yk = W * xn + b;
    f = sum(yk);

    if f >= 0
        clasificacion_final(i) = 1;
    else
        clasificacion_final(i) = -1;
    end
end

disp("==============================================");
disp("CLASIFICACIÓN FINAL DE POSTURAS REALES:");
disp(clasificacion_final);