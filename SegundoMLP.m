%% ==========================================
% 1. INGRESO DE POSTURAS ORIGINALES
%% ==========================================
numOrig = input("Cuántas posturas originales vas a ingresar (10-50): ");

P_real = zeros(2, numOrig);

for i = 1:numOrig
    disp(["Postura " num2str(i)]);
    imu1 = input("   IMU1: ");
    imu2 = input("   IMU2: ");
    P_real(:, i) = [imu1; imu2];
end

%% ==========================================
% 2. GENERACIÓN DE DATOS SINTÉTICOS (MathScript compatible)
%% ==========================================
numSint = 120;
tolerance = 5;   % <-- reemplazamos 'tol' por 'tolerance'

P_sint = zeros(2, numSint);
T_sint = zeros(1, numSint);

for j = 1:numSint

    % índice compatible MathScript
    idx = floor(rand * numOrig) + 1;

    imu1 = P_real(1,idx);
    imu2 = P_real(2,idx);

    % ===== Box-Muller para ruido gaussiano (sin randn) =====
    u1 = rand;
    u2 = rand;
    noise1 = sqrt(-2*log(u1)) * cos(2*pi*u2);

    u3 = rand;
    u4 = rand;
    noise2 = sqrt(-2*log(u3)) * cos(2*pi*u4);
    % ======================================================

    p1 = imu1 + noise1 * tolerance;
    p2 = imu2 + noise2 * tolerance;

    P_sint(:,j) = [p1; p2];

    if (p1>=85 && p1<=110 && p2>=85 && p2<=110)
        T_sint(j) = 1;
    else
        T_sint(j) = -1;
    end
end

%% ==========================================
% 3. FORMAR DATASET FINAL (SIN arrayfun)
%% ==========================================
T_real = zeros(1,numOrig);

for k = 1:numOrig
    if (P_real(1,k)>=85 && P_real(1,k)<=110 && ...
        P_real(2,k)>=85 && P_real(2,k)<=110)
        T_real(k) = 1;
    else
        T_real(k) = -1;
    end
end

P = [P_real P_sint];
T = [T_real T_sint];

%% ==========================================
% 4. NORMALIZACIÓN MANUAL (SIN mapminmax)
%% ==========================================
Pmin = min(P,[],2);
Pmax = max(P,[],2);
% 
% Pn = (P - Pmin)./(Pmax - Pmin)*2 - 1;

Pn = zeros(size(P));

for i = 1:size(P,2)
    Pn(1,i) = (P(1,i) - Pmin(1)) / (Pmax(1) - Pmin(1)) * 2 - 1;
    Pn(2,i) = (P(2,i) - Pmin(2)) / (Pmax(2) - Pmin(2)) * 2 - 1;
end


%% ==========================================
% DEFINICIÓN "MANUAL" DE TANSIG (SIN FUNCTION)
%% ==========================================
% tansig(x) = 2/(1+exp(-2x)) - 1
% derivada = 1 - a^2
% (Solo cálculos dentro del código)

%% ==========================================
% 5. CREACIÓN DE LA RED 2–40–1
%% ==========================================
S1 = 60;
alfa = 0.009;
epocas = 800;

W1 = randn(S1,2)*0.1;
b1 = randn(S1,1)*0.1;

W2 = randn(1,S1)*0.1;
b2 = randn(1,1)*0.1;

[m,n] = size(Pn);
err = zeros(1,epocas);

%% ==========================================
% 6. ENTRENAMIENTO
%% ==========================================
for ep = 1:epocas
    % mse_ep = 0;

    for i = 1:n

        a0 = Pn(:,i);

        % ---------- CAPA OCULTA ----------
        n1 = W1*a0 + b1;
        a1 = (2 ./ (1 + exp(-2*n1))) - 1;   % tansig

        % ---------- CAPA SALIDA ----------
        n2 = W2*a1 + b2;
        a2 = (2 / (1 + exp(-2*n2))) - 1;    % tansig

        % ---------- ERROR ----------
        e = T(i) - a2;
        % ---------- DERIVADAS tansig ----------
        f1 = 1 - a1.^2;
        f2 = 1 - a2^2;

        % ---------- SENSITIVIDADES ----------
        s2 = -2 * f2 * e;
        s1 = f1 .* (W2' * s2);

        % ---------- ACTUALIZAR PESOS ----------
        W2 = W2 - alfa * s2 * a1';
        b2 = b2 - alfa * s2;

        W1 = W1 - alfa* s1*a0';
        b1 = b1 - alfa*s1;

    end

    % err(ep) = mse_ep / n;
end

%% ==========================================
% 7. GRAFICAR BASE SINTÉTICA + FRONTERA
%% ==========================================
figure;
hold on; grid on;
title("Distribución de Datos Sintéticos con Frontera de Decisión");
xlabel("IMU1"); ylabel("IMU2");

plot(P_sint(1, T_sint==1), P_sint(2, T_sint==1), 'g.');
plot(P_sint(1, T_sint==-1), P_sint(2, T_sint==-1), 'r.');

% ---- Frontera ----
x = 60:140;
y = 60:140;

[Xf, Yf] = meshgrid(x, y);
XYf = [Xf(:)'; Yf(:)'];

% Normalizar igual que antes
XYfn = zeros(size(XYf));
for i = 1:size(XYf,2)
    for r = 1:2
        XYfn(r,i) = ((XYf(r,i)-Pmin(r))/(Pmax(r)-Pmin(r)))*2 - 1;
    end
end

Zf = zeros(1, size(XYfn,2));
for i = 1:size(XYfn,2)
    a1 = (2 ./ (1 + exp(-2*(W1*XYfn(:,i)+b1)))) - 1;
    a2 = (2 / (1 + exp(-2*(W2*a1 + b2)))) - 1;
    Zf(i) = a2;
end

Zf = reshape(Zf, size(Xf));

contour(Xf, Yf, Zf, [0 0], 'k', 'LineWidth', 2);
legend("Buena","Mala","Frontera");

%% ==========================================
% 8. FRONTERA + PUNTOS REALES
%% ==========================================
x = 60:140;
y = 60:140;

[X, Y] = meshgrid(x,y);
XY = [X(:)'; Y(:)'];

XYn = zeros(size(XY));
for i = 1:size(XY,2)
    for r = 1:2
        XYn(r,i) = ((XY(r,i)-Pmin(r))/(Pmax(r)-Pmin(r)))*2 - 1;
    end
end

Z = zeros(1, size(XYn,2));
for i = 1:size(XYn,2)
    a1 = (2 ./ (1+exp(-2*(W1*XYn(:,i)+b1)))) - 1;
    a2 = (2 / (1+exp(-2*(W2*a1 + b2)))) - 1;
    Z(i) = a2;
end

Z = reshape(Z, size(X));

figure; hold on; grid on;
title("Frontera de Decisión con Posturas Reales");
xlabel("IMU1"); ylabel("IMU2");

contour(X, Y, Z, [0 0], 'k', 'LineWidth', 2);

xline(85,'r--','LineWidth',2);
xline(110,'r--','LineWidth',2);
yline(85,'b--','LineWidth',2);
yline(110,'b--','LineWidth',2);

plot(P_real(1, T_real==1), P_real(2, T_real==1), 'go', 'MarkerFaceColor','g');
plot(P_real(1, T_real==-1), P_real(2, T_real==-1), 'ro', 'MarkerFaceColor','r');

legend("Frontera","IMU1 lim","IMU1 lim","IMU2 lim","IMU2 lim","Buenas","Malas");

%% ==========================================
% 10. CLASIFICACIÓN FINAL DE POSTURAS REALES
%% ==========================================
clasificacion_final = zeros(1, numOrig);

for i = 1:numOrig
    % Normalizar postura real igual que antes
    p_norm = zeros(2,1);
    for r = 1:2
        p_norm(r) = ((P_real(r,i)-Pmin(r))/(Pmax(r)-Pmin(r)))*2 - 1;
    end

    % Propagación hacia adelante
    a1 = (2 ./ (1 + exp(-2*(W1*p_norm + b1)))) - 1;
    a2 = (2 / (1 + exp(-2*(W2*a1 + b2)))) - 1;

    % Clasificación final
    if a2 >= 0
        clasificacion_final(i) = 1;
    else
        clasificacion_final(i) = -1;
    end
 end

disp("=========================================");
disp("CLASIFICACIÓN FINAL (-1 mala, 1 buena):");
disp(clasificacion_final);