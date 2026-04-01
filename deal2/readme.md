你的项目在 /Users/hongtao/deal2/deal2/ 下，一共 6 个文件，结构很清晰：


deal2/
├── CMakeLists.txt      ← 构建配置
├── dendrite.cc          ← 主程序（C++）
├── cuda_solver.h        ← CUDA 求解器头文件
├── cuda_solver.cu       ← CUDA 求解器实现
├── run.sh               ← CHTC 提交脚本
└── dendrite.def         ← 容器定义文件（新建的）
每个文件的作用
1. dendrite.cc — 主程序，整个模拟的核心

定义物理参数（namespace Params，约第50-110行）：温度、电位、扩散系数等
定义数学辅助函数（约第115-130行）：sigmoid、插值函数 h(x) 及其导数
定义初始条件（InitialCondition，约第135-150行）：3个场变量 ξ、μ̃、φ̃ 的初始值
DendriteProblem 类（约第155行往后）做了这些事：
make_mesh() — 创建矩形网格
setup_system() — 分配自由度、建立稀疏矩阵结构
set_initial_conditions() — 设初始值和边界条件
assemble_system() — 最核心的部分，组装牛顿法的雅可比矩阵和残差向量（约第230-370行）
newton_solve() — 牛顿迭代，每步调用 assemble + CUDA 线性求解
run() — 时间推进主循环，含自适应时间步长
output_results() — 输出 VTK 文件用于可视化
如果你要改物理模型或参数，改这个文件。

2. cuda_solver.h — CUDA 求解器的接口声明

定义了 CudaBiCGSTAB 类的公有接口：init()、update_matrix()、solve()
定义了 CudaSolverTimings 结构体（记录性能数据）
你一般不需要改这个文件，除非要加新的求解器功能
3. cuda_solver.cu — CUDA 求解器的实现

实现了 BiCGSTAB 迭代法 + Jacobi 预处理
包含 6 个 CUDA kernel：
spmv_kernel — 稀疏矩阵向量乘（CSR 格式）
dot_partial_kernel + reduce_kernel — 两阶段向量点积（共享内存归约）
axpy_kernel、copy_kernel、zero_kernel — 向量基本操作
p_update_kernel — BiCGSTAB 的 p 向量更新
diag_inv_kernel + precond_kernel — Jacobi 预处理
如果你要优化 GPU 性能，改这个文件。

4. CMakeLists.txt — 告诉 CMake 怎么编译

找到 deal.II 库
把 cuda_solver.cu 编译成 CUDA 静态库
把 dendrite.cc 编译成可执行文件，链接 deal.II + CUDA 库
如果你要加新的源文件，改这里。

5. run.sh — CHTC 上提交任务的脚本

SLURM 配置（申请 GPU、内存、时间）
用 Apptainer 容器编译并运行程序

6. dendrite.def — Apptainer 容器定义

基于 NVIDIA CUDA 11.8 镜像
自动从源码编译安装 deal.II
构建一次后生成 dendrite.sif，之后可反复使用
数据流简图

dendrite.cc (deal.II 组装矩阵/向量)
       │
       ├─ 提取 CSR 格式 ──→ cuda_solver.cu (GPU 上求解线性系统)
       │                          │
       │                    解返回 CPU
       │                          │
       ├─ 牛顿迭代更新解 ←────────┘
       │
       └─ 输出 VTK 文件 → output/*.vtu
简单来说：deal.II 负责物理建模和有限元组装，CUDA 负责加速线性求解，两者通过 CSR 稀疏矩阵格式传递数据。