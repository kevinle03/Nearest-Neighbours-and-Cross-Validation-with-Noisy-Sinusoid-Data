import os
import numpy as np
import matplotlib.pyplot as plt
import A1

# Constructing the data set
def construct_data(num_samples):
    # x values on interval 0 to 1
    x = np.linspace(0., 1., num_samples)
    # t values following the relation sin(2*pi*x) + epsilon, where epsilon has mean 0 and variance 0.04
    t = np.sin(2*np.pi*x) + 0.2 * np.random.randn(num_samples)
    return x, t

# k-NN algorithm
def k_NN_predictor(x_train, t_train, x_test, k):
    # calculate euclidean distance (assumes only 1 feature)
    distance = (np.transpose(np.atleast_2d(x_test)) - np.atleast_2d(x_train)) ** 2
    # sort the distances and get index of k smallest distance values
    k_nearest = np.argsort(distance, axis=1)[:, :k]
    # for each x value in the test set, get mean t value of the k nearest points in training set
    prediction = np.zeros(x_test.shape)
    for i in range(len(x_test)):
        prediction[i] = np.mean(t_train[k_nearest[i, :]])
    return prediction

# compute the MSE
def compute_MSE(x_train, t_train, x_test, t_test, k):
    # call the k_NN_predictor function
    prediction = k_NN_predictor(x_train, t_train, x_test, k)
    # compute MSE
    mse = np.mean((t_test - prediction) ** 2)
    return mse

# compute cross-validation MSE
def cross_valid(x_train, t_train, k, num_folds):
    # get number of training samples
    num_samples = len(x_train)
    # create a randomly shuffled array of indexes
    idx = np.arange(num_samples)
    np.random.shuffle(idx)
    # split array of indexes into num_folds number of folds
    folds = np.array_split(idx, num_folds)
    # iterate through each fold with that fold being the validation set, and remaining folds the train set
    fold_mse = np.zeros(num_folds)
    for i in range(num_folds):
        valid_idx = folds[i]
        x_valid_fold = x_train[valid_idx]
        t_valid_fold = t_train[valid_idx]
        train_idx = np.concatenate([folds[j] for j in range(len(folds)) if j != i]).flatten()
        x_train_fold = x_train[train_idx]
        t_train_fold = t_train[train_idx]
        fold_mse[i] = compute_MSE(x_train_fold, t_train_fold, x_valid_fold, t_valid_fold, k)
    # compute the average MSE over all folds
    mse = np.mean(fold_mse)
    return mse

def main():
    # create directory for plots
    plot_dir = 'A2_plots'
    os.makedirs(plot_dir, exist_ok=True)

    np.random.seed(5350)

    # construct the training and testing data sets
    x_train, t_train = construct_data(201)
    x_test, t_test = construct_data(101)

    # iterate over different k values from 1 to 60, and compute train MSE and cross-validation MSE
    k_range = range(1, 61)
    train_mse = np.zeros(len(k_range))
    cross_valid_mse = np.zeros(len(k_range))
    for i in range(len(k_range)):
        k = k_range[i]
        train_mse[i] = compute_MSE(x_train, t_train, x_train, t_train, k)
        cross_valid_mse[i] = cross_valid(x_train, t_train, k, 5)
    # plot training and cross-validation MSE vs. k
    plt.figure(dpi=300)
    plt.plot(k_range, train_mse, 'bo-', label='Training MSE')
    plt.plot(k_range, cross_valid_mse, 'go-', label='Cross-Validation MSE')
    plt.xlabel('k')
    plt.ylabel('MSE')
    plt.title('Training and cross-validation MSE vs k, for k-NN model')
    plt.grid(True)
    plt.legend()
    plt.savefig(os.path.join(plot_dir, 'MSE_vs_k.png'))

    # find the k value with the lowest MSE and print its MSE performance
    min_mse_idx = np.argmin(cross_valid_mse)
    k_best = k_range[min_mse_idx]
    cross_valid_mse_best = cross_valid_mse[min_mse_idx]
    print(f'The best cross-validation MSE performance is {cross_valid_mse_best} with k={k_best}')

    # plot the training and test point predictions with the optimal curve
    x_plot = np.linspace(0.,1.,10000)
    f_true = np.sin(2*np.pi*x_plot)
    prediction_train = k_NN_predictor(x_train, t_train, x_train, k_best)
    prediction_test = k_NN_predictor(x_train, t_train, x_test, k_best)
    plt.figure(dpi=300)
    plt.plot(x_train, prediction_train, 'bo', markersize=4, label='Training set predictions')
    plt.plot(x_test, prediction_test, 'go', markersize=4, label='Test set predictions')
    plt.plot(x_plot, f_true, 'r', label='f_true(x)')
    plt.xlabel('x')
    plt.ylabel('f(x)')
    plt.title(f'Training and test point predictions, and optimal curve f_true(x)')
    plt.grid(True)
    plt.legend()
    plt.savefig(os.path.join(plot_dir, f'prediction_k={k_best}_and_f_true.png'))

    # recreating the regression predictor with M=8 and lambda=10**-4 from A1
    N = 9
    M = N - 1
    train_arr = np.linspace(0.,1.,N)
    X_train = A1.create_X_matrix(N, M, train_arr)
    T_train = np.sin(2*np.pi*train_arr) + 0.2 * np.random.randn(N)
    sc = A1.StandardScaler()
    X_train_st = sc.fit_transform(X_train)
    B_best = A1.create_B_matrix(M, 10**-4)
    w_reg_best = A1.train_weights_with_reg(X_train_st, T_train, N, B_best)
    X_test = A1.create_X_matrix(len(x_test), M, x_test)
    X_test_st = sc.transform(X_test)
    # predicting on test set using the regression model
    prediction_test_A1 = X_test_st @ w_reg_best
    # predicting on the test set using the optimal curve
    prediction_opt = np.sin(2*np.pi*x_test)
    plt.figure(figsize=(12, 6), dpi=300)
    plt.plot(x_test, prediction_test_A1, 'bo', markersize=4, label='Test set predictions with best regression model')
    plt.plot(x_test, prediction_test, 'go', markersize=4, label='Test set predictions with best k-NN model')
    plt.plot(x_test, prediction_opt, 'ro', markersize=4, label='Test set predictions with f_opt(x)')
    plt.xlabel('x')
    plt.ylabel('f(x)')
    plt.title(f'Test set predictions with the regression model, k-NN model and optimal model f_opt(x)')
    plt.grid(True)
    plt.legend()
    plt.savefig(os.path.join(plot_dir, f'prediction_regression_kNN_fopt.png'))

    prediction_test_A1_mse = np.mean((t_test - prediction_test_A1) ** 2)
    prediction_opt_mse = np.mean((t_test - prediction_opt) ** 2)
    prediction_test_mse = np.mean((t_test - prediction_test) ** 2)
    print(f'The regression (M=8, lambda=0.0001) MSE on the test set is {prediction_test_A1_mse}')
    print(f'The k-NN (k={k_best}) MSE on the test set is {prediction_test_mse}')
    print(f'The optimal (f=sin(2*pi*x)) MSE on the test set is {prediction_opt_mse}')

if __name__ == "__main__":
    main()