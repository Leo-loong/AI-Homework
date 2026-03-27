# -------------------- TODO (实验二) --------------------
# 根据 reg_type 计算正则项损失 reg_loss（通常不对偏置项正则化）
# 提示:
#   - 获取模型权重: weights = model.linear.weight
#   - 若 reg_type == 'l1': reg_loss = lambda_ * Σ|w_i|
#     使用 paddle.sum(paddle.abs(weights))
#   - 若 reg_type == 'l2': reg_loss = lambda_ * Σ(w_i^2)
#     使用 paddle.sum(paddle.square(weights))
#   - 否则: reg_loss = 0
weights = model.linear.weight
if reg_type == 'l1':
    reg_loss = lambda_ * paddle.sum(paddle.abs(weights))
elif reg_type == 'l2':
    reg_loss = lambda_ * paddle.sum(paddle.square(weights))
else:
    reg_loss = 0.0

# -------------------------------------------------------

# -------------------- TODO (实验三-1) --------------------
# 实现 forward 前向传播方法
# 提示: 先通过 self.linear(x) 做线性变换，再通过 self.sigmoid() 将输出映射到 (0,1)
# 返回值应为概率值
def forward(self, x):
    linear_output = self.linear(x)
    prob = self.sigmoid(linear_output)
    return prob
# ---------------------------------------------------------

# -------------------- TODO (实验三-2) --------------------
# 计算模型输出并使用二元交叉熵损失
# 提示:
#   1. 先调用 model(X_tensor) 得到预测概率 outputs
#   2. 使用 paddle.nn.functional.binary_cross_entropy(outputs, y_tensor) 计算损失
outputs = model(X_tensor)
loss = paddle.nn.functional.binary_cross_entropy(outputs, y_tensor)
# ---------------------------------------------------------


# ------------------------TODO (实验四)------------------------
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn import metrics
import joblib


def train_4(X_train_dtm, y_train):
    # -------------------- TODO (实验四) --------------------
    # 自行探索 sklearn 库中的分类模型并完成训练
    # 提示:
    #   1. 创建模型，例如: model = LogisticRegression(max_iter=300, solver='lbfgs')
    #      也可尝试 SVM、随机森林等其他分类器
    #   2. 调用 model.fit(X_train_dtm, y_train) 训练模型
    #   3. 可以尝试调整参数（如 C、penalty、solver 等）观察效果变化
    # -------------------------------------------------------

    # 梯度提升机
    model = GradientBoostingClassifier(
        n_estimators=100,
        learning_rate=0.1,
        max_depth=3,
        min_samples_split=2,
        min_samples_leaf=1,
        subsample=1.0,
        random_state=42
    )

    # 训练模型
    print("开始训练模型...")
    model.fit(X_train_dtm, y_train)

    # 保存模型
    model_path = "sklearn.pkl"
    joblib.dump(model, model_path)  # 保存模型
    print(f"训练完成，模型已保存至：{model_path}")

    return model_path


def evaluate_4(model_path, X_test_dtm, y_test):
    model = joblib.load(model_path)  # 加载模型
    y_pred = model.predict(X_test_dtm)  # 预测
    return y_pred


# 训练和评估
print("=" * 50)
print("开始实验四：sklearn分类模型训练与评估")
print("=" * 50)

model_path = train_4(X_train_selected, y_train)
y_pred = evaluate_4(model_path, X_test_selected, y_test)

# 评估指标输出
print("\n" + "=" * 50)
print("模型评估结果")
print("=" * 50)
print("\n在测试集上的混淆矩阵：")
print(metrics.confusion_matrix(y_test, y_pred))

print("\n在测试集上的分类结果报告：")
print(metrics.classification_report(y_test, y_pred))

print("在测试集上的 f1-score：")
print(metrics.f1_score(y_test, y_pred))