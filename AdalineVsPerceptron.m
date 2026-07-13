clc;
clear all;
close all;

% ========================
% Cargar imágenes
% ========================
img_conejo = imread("conejo.jpg");
img_oso    = imread("oso.jpg");

% ========================
% Datos de entrenamiento
% ========================
p1 = [1;4]; p2 = [1;5]; p3 = [2;4]; p4 = [2;5]; % Conejos
p5 = [3;1]; p6 = [3;2]; p7 = [4;1]; p8 = [4;2]; % Osos
P = [p1,p2,p3,p4,p5,p6,p7,p8];
[m,n] = size(P);
S = n;

T_perceptron = [0 0 0 0 1 1 1 1];     % Salidas deseadas para Perceptrón
T_adaline    = [-1 -1 -1 -1 1 1 1 1]; % Salidas deseadas para Adaline

epochs = 50;

% ========================
% Entrenamiento Perceptrón
% ========================
W_p = rand(1, m);
b_p = rand;
E_p = zeros(1, epochs * S); % Ahora almacenamos error en cada iteración
kP = 1; % Contador de iteraciones

for i = 1:epochs
    for j = 1:S
        a = hardlim(W_p * P(:,j) + b_p);
        e = T_perceptron(j) - a;
        W_p = W_p + e * P(:,j)';
        b_p = b_p + e;
        E_p(kP) = abs(e);
        kP = kP + 1;
    end
end

% ========================
% Entrenamiento Adaline
% ========================
W_a = rand(1, m);
b_a = rand;
R = (1/n) * P * P';
lambda = max(eig(R));
alpha_main = 1/(4*lambda);
E_a = zeros(1, epochs * S); % Error en cada iteración
kA = 1; % Contador de iteraciones

for i = 1:epochs
    for j = 1:S
        a = purelin(W_a * P(:,j) + b_a);
        e = T_adaline(j) - a;
        W_a = W_a + 2 * alpha_main * e * P(:,j)';
        b_a = b_a + 2 * alpha_main * e;
        E_a(kA) = e;
        kA = kA + 1;
    end
end

% ========================
% Fronteras Adaline con otros alphas
% ========================
alphas = [1/(4*lambda), 1/(16*lambda)];
W_others = cell(1, length(alphas));
b_others = cell(1, length(alphas));
E_others = cell(1, length(alphas)); % Para almacenar errores de otros alphas

for k = 1:length(alphas)
    Wa = rand(1, m);
    ba = rand;
    E_others{k} = zeros(1, epochs * S);
    kA_other = 1;
    
    for i = 1:epochs
        for j = 1:S
            a = purelin(Wa * P(:,j) + ba);
            e = T_adaline(j) - a;
            Wa = Wa + 2 * alphas(k) * e * P(:,j)';
            ba = ba + 2 * alphas(k) * e;
            E_others{k}(kA_other) = e;
            kA_other = kA_other + 1;
        end
    end
    W_others{k} = Wa;
    b_others{k} = ba;
end

% ========================
% Visualización comparativa
% ========================
figure;

% ------------------------
% Subplot 1: Clasificación y fronteras
% ------------------------
subplot(2,2,[1 2]);
hold on;
title('Clasification');
xlabel('x'); ylabel('y');

[x1, x2] = meshgrid(-1:0.1:6, -1:0.1:6);
grid_points = [x1(:)'; x2(:)'];

% Clasificación Perceptrón
a_p = hardlim(W_p * grid_points + b_p);
plot(grid_points(1,a_p==1), grid_points(2,a_p==1), 'm.', 'MarkerSize', 2);
plot(grid_points(1,a_p==0), grid_points(2,a_p==0), 'c.', 'MarkerSize', 2);

% Clasificación Adaline
a_a = purelin(W_a * grid_points + b_a);
plot(grid_points(1,a_a>=0), grid_points(2,a_a>=0), 'r.', 'MarkerSize', 1);
plot(grid_points(1,a_a< 0), grid_points(2,a_a< 0), 'b.', 'MarkerSize', 1);

% Datos originales
h_conejos = plot(P(1,1:4), P(2,1:4), 'ko', 'MarkerFaceColor','k', 'MarkerSize', 8);
h_osos    = plot(P(1,5:8), P(2,5:8), 'go', 'MarkerFaceColor','g', 'MarkerSize', 8);

% Líneas de decisión
x_vals = linspace(-1,6,100);
if W_p(2) ~= 0
    y_vals_p = -(W_p(1)*x_vals + b_p)/W_p(2);
    h_perceptron = plot(x_vals, y_vals_p, 'k--', 'LineWidth', 2);
end

% Línea Adaline principal
if W_a(2) ~= 0
    y_vals_a = -(W_a(1)*x_vals + b_a)/W_a(2);
    h_adaline = plot(x_vals, y_vals_a, 'r-', 'LineWidth', 2);
end

% Líneas para otros alphas
colors = {'m:', 'g-.'};
labels = {'Adaline \alpha = 1/8\lambda', 'Adaline \alpha = 1/16\lambda'};
h_other = cell(1,length(alphas));
for k = 1:length(alphas)
    Wa = W_others{k};
    ba = b_others{k};
    if Wa(2) ~= 0
        yk = -(Wa(1)*x_vals + ba)/Wa(2);
        h_other{k} = plot(x_vals, yk, colors{k}, 'LineWidth', 2);
    end
end

% legend([h_conejos, h_osos, h_perceptron, h_adaline, h_other{1}, h_other{2}], ...
%        {'Rabbits','Bears','Perceptron','Adaline \alpha = 1/8\lambda', ...
%         'Adaline \alpha = 1/4\lambda','Adaline \alpha = 1/16\lambda'}, ...
%        'Location','northeastoutside', 'FontSize', 10);
legend([h_conejos, h_osos, h_perceptron, h_adaline, h_other{1}, h_other{2}], ...
       {'Clase 1','Clase 2','Perceptron','Adaline \alpha = 1/8\lambda', ...
        'Adaline \alpha = 1/4\lambda','Adaline \alpha = 1/16\lambda'}, ...
       'Location','northeastoutside', 'FontSize', 10);
axis equal;
grid on;

% ------------------------
% Subplot 3: Error Perceptrón
% ------------------------
subplot(2,2,3);
plot(1:length(E_p), E_p, 'b', 'LineWidth', 1);
xlabel('Iterations'); 
ylabel('Error');
title('Perceptron Error');
grid on;
xlim([1 length(E_p)]);

% ------------------------
% Subplot 4: Error Adaline
% ------------------------
subplot(2,2,4);
hold on;
plot(1:length(E_a), E_a, 'r', 'LineWidth', 1, 'DisplayName', '\alpha = 1/8\lambda');
for k = 1:length(alphas)
    plot(1:length(E_others{k}), E_others{k}, 'LineWidth', 1, ...
         'DisplayName', sprintf('\\alpha = 1/%d\\lambda', 4*2^(k-1)));
end
xlabel('Iterations'); 
ylabel('Error');
title('Adaline Error');
legend('show', 'Location', 'northeast');
grid on;
xlim([1 length(E_a)]);

% ========================
% Clasificación de nuevo punto con imágenes
% ========================
fprintf('\n--- Clasification of new point ---\n');
x_user = input('Insert a new x value: ');
y_user = input('Insert a new y value: ');
P_user = [x_user; y_user];

out_p = hardlim(W_p * P_user + b_p);
out_a = purelin(W_a * P_user + b_a);
out_a = out_a >= 0;

figure('Name','Clasification by user images', 'Position', [200, 200, 800, 400]);

subplot(1,2,1);
if out_p == 0
    imshow(img_conejo);
    title('Perceptron classify as Rabbit');
else
    imshow(img_oso);
    title('Perceptron classify as Bear');
end

subplot(1,2,2);
if out_a == 0
    imshow(img_conejo);
    title('Adaline classify as Rabbit');
else
    imshow(img_oso);
    title('Adaline classify as Bear');
end

sgtitle('Clasification of the enter point');