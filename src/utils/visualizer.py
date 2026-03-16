import matplotlib.pyplot as plt
import seaborn as sns

def plot_recon(real, recon, save_path):
    plt.figure(figsize=(12,4))
    plt.subplot(1,2,1)
    plt.plot(real.T)
    plt.title('Real Fault Windows')
    plt.subplot(1,2,2)
    plt.plot(recon.T)
    plt.title('Conv-VAE Recon')
    plt.savefig(save_path)
    plt.close()

def plot_rul_pred(true, pred, save_path):
    plt.figure(figsize=(10,6))
    plt.plot(true, label='True RUL')
    plt.plot(pred, label='Predicted')
    plt.legend()
    plt.savefig(save_path)
    plt.close()

def plot_shap_importance(shap_vals, features, save_path):
    sns.barplot(x=np.mean(np.abs(shap_vals),0), y=features)
    plt.savefig(save_path)
    plt.close()

def plot_policy(history_health, history_actions, save_path):
    plt.figure(figsize=(12,6))
    plt.plot(history_health)
    actions = np.array(history_actions)
    plt.scatter(np.where(actions==0)[0], [history_health[i] for i in np.where(actions==0)[0]], c='g', label='Normal')
    plt.scatter(np.where(actions==1)[0], [history_health[i] for i in np.where(actions==1)[0]], c='r', marker='x', label='Stop')
    plt.scatter(np.where(actions==2)[0], [history_health[i] for i in np.where(actions==2)[0]], c='orange', label='Eco')
    plt.legend()
    plt.savefig(save_path)
    plt.close()

