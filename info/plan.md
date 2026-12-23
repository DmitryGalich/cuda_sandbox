## **Проект №1. CPU vs GPU: первое знакомство с CUDA**

Сложность: 1/5

[How a GPU Actually Works (I Wrote Kernels to Prove It) — chaoticengineer.dev](https://images.openai.com/static-rsc-4/CiInBwbe1QdLNH4ZtKGZ5hJzCo7QBXjKdC8k0PRkEGBoWV0h2miW73zZLCagTmLzvEoDAqDs9TM5I-rHqwhaGKS6GRHPJZRj8FMJ5EIiMzH8rgAdkEKQMZW1sCx7ovLoyHKKa0ws7eQVyv-JGrIAnH3TFVyY3VNCe8lBU14ULWk?purpose=inline)

[chaoticengineer.dev](https://chaoticengineer.dev/blog/gpu-blog/?utm_source=chatgpt.com)

**Цель:** понять, как устроена модель исполнения CUDA.

Написать программу, которая складывает два массива:

\\[ C_i=A_i+B_i \\]

Сделать две реализации:

1. Обычная C++ на CPU.
2. CUDA kernel на GPU.

Что изучить:

- `__global__`;
- `__device__`;
- `__host__`;
- `cudaMalloc`;
- `cudaMemcpy`;
- `cudaFree`;
- `blockIdx`;
- `threadIdx`;
- `blockDim`;
- `gridDim`.

Первый kernel:

```
__global__ void vector_add(
    const float* a,
    const float* b,
    float* c,
    int n
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < n) {
        c[idx] = a[idx] + b[idx];
    }
}
```

**Что должно получиться:**

- CPU и GPU версии;
- проверка совпадения результатов;
- замеры времени;
- график зависимости времени от размера массива.

Главный вопрос, на который нужно ответить: почему GPU не всегда быстрее CPU?

Это очень важный первый эксперимент.

## **Проект №2. GPU Memory Explorer**

Сложность: 1.5/5

[Five basic performance advice for porting kernels to the GPU - Rémi Bourgeois's blog](https://images.openai.com/static-rsc-4/eJA41p5EfU9E79dwS-eNlawNnVQ5r9uk3tfDYjjd_W9O36QufhqMS0DV2vUXUJTT9AovPHkb4ZjZRhB0WPh2LGE5q6naYiAcQeqIqUSOFjb9yNRVwDjVFTi3GZLCFG1wOG-Eds1QaAjQjebB8RmznS3UhntDqjhQ5OeFZQp0dj4?purpose=inline)

[rbourgeois33.github.io](https://rbourgeois33.github.io/posts/post1/?utm_source=chatgpt.com)

**Цель:** понять, как GPU работает с памятью.

Написать три программы:

1. Чтение большого массива из global memory.
2. Обработка данных через shared memory.
3. Повторное использование данных из shared memory.

Пока не нужно делать сложные алгоритмы.

Изучить:

- Global Memory.
- Shared Memory.
- Registers.
- L1/L2 Cache.
- Memory Coalescing.
- Memory Bandwidth.

**Эксперименты:**

- Последовательное чтение массива.
- Чтение с большим шагом (strided access).
- Чтение с повторным использованием данных.
- Разные размеры блока: 128, 256, 512 потоков.

Результат: таблица производительности для каждого варианта.

Это первый проект, где ты начнешь понимать, почему один CUDA-код быстрее другого.

## **Проект №3. Parallel Reduction**

Сложность: 2/5

[CUDA by Numba Examples: Threading the Needle | by Carlos Costa, Ph.D. | TDS Archive | Medium](https://images.openai.com/static-rsc-4/5YBWhRM6LZO_19pui47Bcab-i-mhbAk-uGwOMwZI7rG4HY8h9J6aM3PuhwpCLpX2OO-X_BMZLfz8bJ2c2XPR2oG-9kQ_KZNpioijPgSdd17kmSSug5rmBE5sjlHkg4NA2nLD_EMmsRZ0NRmAsrAtQ-dYCLfEg7ZmsXfTHa9MVhw?purpose=inline)

[medium.com](https://medium.com/data-science/cuda-by-numba-examples-215c0d285088?utm_source=chatgpt.com)

**Цель:** научиться синхронизировать потоки и объединять их результаты.

Задача:

\\[ S=\sum\_{i=0}^{N-1}x_i \\]

Реализовать последовательно три версии.

**Версия A — CPU:**

Обычный цикл на C++.

**Версия B — GPU:**

Каждый поток суммирует часть массива, затем результаты объединяются через shared memory.

**Версия C — GPU optimized:**

Использовать warp shuffle:

```
__shfl_down_sync(
    0xffffffff,
    value,
    offset
);
```

Изучить:

- Parallel Reduction.
- `__shared__`.
- `__syncthreads()`.
- Warp.
- Warp Shuffle.
- Atomic Operations.

**Результат:** три реализации, сравнение скорости и анализ масштабирования.

Это один из самых полезных проектов для понимания CUDA. После него RMSNorm станет гораздо понятнее.

## **Проект №4. Matrix Multiplication**

Сложность: 3/5

[CUDA Memory Architecture](https://images.openai.com/static-rsc-4/OkfkDJmPUDIM7uz7MHUhA_qJvaACDbrUW9gGiR0t9XL8YcCkbiOV0HyibPC59UXJUR-xLOqZtpa67C5UXxjdE95J3VqSbgUN1dxD5pV4JY4yQ3bPD1xAufpSSecYXVWUrdqOu9BhFropgTktSu03bCSWfGhit1xxXn3Cg96NUC0?purpose=inline)

[ajdillhoff.github.io](https://ajdillhoff.github.io/notes/cuda_memory_architecture/?utm_source=chatgpt.com)

**Цель:** научиться работать с двумерными данными и shared memory.

Вычислить:

\\[ C=A\cdot B \\]

Где:

- A: M × K;
- B: K × N;
- C: M × N.

Реализовать:

1. Наивное умножение матриц.
2. Tiled Matrix Multiplication.
3. Версию с shared memory.

Сравнить с cuBLAS.

Изучить:

- 2D Grid и 2D Blocks.
- Tiling.
- Shared Memory.
- Memory Reuse.
- Register Pressure.
- Arithmetic Intensity.

**Почему это важно:** матричное умножение — фундамент практически всех нейросетевых вычислений.

Здесь ты впервые столкнешься с настоящей оптимизацией вычислений, а не только с чтением и записью памяти.

## **Проект №5. Image Processing на CUDA**

Сложность: 3/5

[图像灰度化处理 - crossoverpptx - 博客园](https://images.openai.com/static-rsc-4/Ms6e9gdrnfbqG_EoBvHedRe4O-9MuxiBadIwpsuBwGzAF2FFwhrcbGjfbLyv_FMBZdUxPxQrbae8s-K4CclYD69J8uuXu_kjlaukzvtRFZXxv-NKx8lbSOTW9N-x42WIAKB9hijgA4TdlEc9nVoaw7jBN2tbZ-YcBbdZY4Y9K8w?purpose=inline)

[Learn Noise Reduction and Smoothing | Image Processing with OpenCV](https://images.openai.com/static-rsc-4/8FE5BK11bBSzuxYq-CKy9nDC9gpRDUuS-gCXdIGlTwLn1lgtP4AgJc01P2DkmcWhXPdEUlK0SYLP_yz7M4Wi0NciWYX8y_E4M7Gw0nJTJn_nXww48q8NefVs5vj1T7bjNTm9j8S16gzqAmiXjjaz58JItzJA1auCC6CBNj8noyg?purpose=inline)

[Edge detection using Prewitt, Scharr and Sobel Operator](https://images.openai.com/static-rsc-4/NKy-jYX6uHuABJ3HXYD190ZHJq75fQ6ysytx6b4SVoTwVAaIUq256zC1QzzP0yW_kab1j5mICpv9BYcdv_IQVqEmZoiyfeu3ojoPkR23kh2NyC35F4Y_cswUpkFIrqe6qcMYPi66td6Ekeaaair789Jk8JzzZpw_gq5nJZIdjWc?purpose=inline)

8

**Цель:** применить CUDA к задаче, результат которой можно визуально оценить.

Сделать небольшую библиотеку обработки изображений.

Функции:

- Grayscale.
- Gaussian Blur.
- Sobel Edge Detection.

Особенно интересен Gaussian Blur.

Каждый пиксель вычисляется на основании соседних пикселей. Можно экспериментировать с shared memory и локальным повторным использованием данных.

Изучить:

- 2D Memory Access.
- Halo Regions.
- Boundary Conditions.
- Shared Memory Tiling.
- Разделение работы между блоками.

Этот проект полезен тем, что учит думать о данных и их локальности.

## **Проект №6. RMSNorm + Softmax**

Сложность: 3.5/5

[One Piece of Math — Samuel Vaiter](https://images.openai.com/static-rsc-4/vms4ndVoeY70p8gHnjDmT2t0A4G83ymVgOc3lTAGnVzJKIxnBZlW7XPb4SC14xsIwPwgScUKICgelF2a9T1jkSsdJrKnDJ-ZitldbMXCfwpGFHoalC87-eNfsf1DXyo8f0s9TAPstKPGrLGdPVhrf7PlcIUcpagX4qPJoNxQDmk?purpose=inline)

[samuelvaiter.com](https://samuelvaiter.com/one-piece/index.html?utm_source=chatgpt.com)

Теперь начинаем непосредственно двигаться к ML Systems.

Реализовать:

**RMSNorm:**

\\[ y_i=\frac{x_i}{\sqrt{\operatorname{mean}(x^2)+\epsilon}}\cdot w_i \\]

**Softmax:**

\\[ y_i=\frac{e^{x_i-\max(x)}}{\sum_j e^{x_j-\max(x)}} \\]

Для обеих операций:

- CPU reference.
- Наивная CUDA-версия.
- Оптимизированная CUDA-версия.
- Проверка численной точности.
- Benchmark.

Изучить:

- FP32.
- FP16.
- Numerical Stability.
- Reduction.
- Kernel Fusion.

**Результат:** две настоящие операции, которые используются в Transformer-архитектурах.

## **Проект №7. GEMV и GEMM Benchmark**

Сложность: 4/5

[The Brain of AI, Moving Faster  | TechBlog | Research | Samsung SDS](https://images.openai.com/static-rsc-4/iEhS9YQ0_NMp_C5eDZl0PQPjPEeUX2lBkZAlzHWkH6YIGXbCnJHmCrRswhtAKzqeydYoEJnbfd2PNNCBPnKjTwSwm2mhDVIclkJViSsX5LDw-jr4b0V7_4A8-Qo3W_gmaX0__SJGEG7stLoF9q6VrM9mVIxGiQkLYzfc_8_e5EE?purpose=inline)

[samsungsds.com](https://www.samsungsds.com/en/research-blog/pim-inference-acceleration.html?utm_source=chatgpt.com)

Здесь начинается серьезная подготовка к LLM-инференсу.

Реализовать:

\\[ y=W\cdot x \\]

Сначала FP32, затем FP16.

Сравнить:

- собственный CUDA GEMV;
- cuBLAS GEMV;
- cuBLAS GEMM при batch size 1, 2, 4, 8, 16.

Изучить:

- Matrix Layout.
- Warp per Row.
- Vectorized Memory Access.
- FP16.
- FP32 Accumulation.
- Arithmetic Intensity.
- Roofline Model.

**Результат:** полноценный benchmark, показывающий, как GPU выполняет линейные слои нейросети.

## **Проект №8. Мини-LLM Inference Runtime**

Сложность: 5/5

[大模型推理新规，系统优化打破大模型推理瓶颈，揭秘背后的原因！\_Decode_Prefill_研究](https://images.openai.com/static-rsc-4/lI9ffSJ5wr9r6fsZfcOQr6TVmtt-2otLIL8JgY_Re3BBs3ys3k4sdgSKISD0t8DwEp4NEnTraFrOkgH-QUY75iYiYCGSkJYnfLbzPQfhTVJcsbxjGnSK5YuYP3dxAQihdM6EaSSsmFLgO00QE0W_8Ta1-vAFBw2u6P8Lo2_OBnM?purpose=inline)

[sohu.com](https://www.sohu.com/a/968463250_122481650?utm_source=chatgpt.com)

Только теперь стоит переходить к изначальному cuda-llm-ops.

Сделать небольшой runtime, который выполняет один Transformer Decoder Block.

Компоненты:

- Linear.
- RMSNorm.
- RoPE.
- Attention.
- KV Cache.
- Softmax.
- Residual Connection.

Сначала можно использовать готовые матричные операции cuBLAS, а собственные CUDA kernels подключать постепенно.

Не нужно сразу реализовывать полноценную загрузку Llama или Qwen. Цель — понять вычислительный граф и научиться исполнять его.

# **3. Что учить параллельно с проектами**

Я бы выделил четыре направления.

| Направление           | Что изучать                                          |
| --------------------- | ---------------------------------------------------- |
| C++                   | RAII, templates, move semantics, memory management   |
| Computer Architecture | Cache, RAM, registers, SIMD, memory hierarchy        |
| Parallel Programming  | Threads, synchronization, race conditions, reduction |
| CUDA                  | Kernels, warps, blocks, shared memory, profiling     |

Важный момент: не нужно сначала проходить огромный курс Computer Architecture, а потом начинать CUDA. Изучай архитектуру по мере возникновения вопросов в проектах.

Например, при реализации Reduction разбираешь warp и синхронизацию. При Matrix Multiplication — cache, shared memory и tiling.

# **4. Какие материалы использовать**

Я бы не покупал сразу несколько курсов. Начал бы с официальных материалов NVIDIA.

[CUDA C Programming Guide | PDF | Kernel (Operating System) | Interoperability](https://images.openai.com/static-rsc-4/AobRO4MbvZI-NnyFPCLcUl_-dxduaFN_IL0MJKFo8bfog3z3M1KPh1TtK5qjSYj2mqBGrc1RwMxJVd0IB1n9AZV80ZdPr4J85hGvnljrRN8HDkcmnKOr_S29HTChgjk67ORxiPHHvl14d5X2rKIV-K7HX3eI6uOfWWFGFFgU2ms?purpose=inline)

**1. CUDA C++ Programming Guide**

Основной справочник. Читать постепенно, начиная с Introduction и Programming Model.

[Открыть руководство NVIDIA](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/intro-to-cuda-cpp.html?utm_source=chatgpt.com)

[An Even Easier Introduction to CUDA – Daidu.ai](https://images.openai.com/static-rsc-4/BuPqBJCn7OZSstRhA6iCSTvbFeGyOItfBHaVT4vXx9md5NsQs_tbc6Mxg1VdH78S0SI-fJO3h8oXywJ9bOVBLsN2FYaZysOnRIpFWsClqZLTx45ZPtCmYJjr4m14_ZMd4Sb0ikc8-oabp6_h-oy76YTUW-BvW-2o0mS9Kj2raJw?purpose=inline)

**2. An Even Easier Introduction to CUDA**

Особенно рекомендую тебе: материал рассчитан на разработчиков, которые уже знают C++.

[Открыть статью](https://developer.nvidia.com/blog/even-easier-introduction-cuda/%0A?utm_source=chatgpt.com)

[AI Solutions                     – MITXPC](https://images.openai.com/static-rsc-4/IcjlyvzWgAMNdOhOytdBRKNyKA_r0bVPnlU6Yr8hdE7wUdUBWPQGKvQ57geoFkRmrcVb54pePtKBIu083eWCIGTSGM3LkJ0puGIkwJK3JEB7TpFcfoKrPB523wHrRWoMxY5ZoJIu9PrVnyQnAQizij4AZJwhuMYlecVz2oJ1sZg?purpose=inline)

**3. NVIDIA CUDA Samples**

Огромная коллекция примеров. Не пытайся изучать все сразу. Начни с Vector Add и Reduction.

[Открыть CUDA Samples](https://docs.nvidia.com/cuda/cuda-samples/?utm_source=chatgpt.com)

[CUDA C Best Practices Guide](https://images.openai.com/static-rsc-4/U4FMxhjajUUSTPi3oWCYaxRO9Gwf6q3aLgFllZEwXaUK_yA31YQO5zLFDuctr5cCG5WtainnusACVNcrcm7URKbCCVHIZIW4V-ldCA09RYLsNnaZD3yJMQK_n3UFbxddvTSj7siDUfzmvF8s0h4GXAce43zlybsdKJDqKPaUcqk?purpose=inline)

**4. CUDA C++ Best Practices Guide**

Использовать начиная с проектов №2–3. Там много полезного о производительности, памяти и профилировании.

[Открыть Best Practices Guide](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/?utm_source=chatgpt.com)

Ещё один полезный ресурс — [CUDA Refresher: The CUDA Programming Model](https://developer.nvidia.com/blog/cuda-refresher-cuda-programming-model?utm_source=chatgpt.com).

# **5. Твой первый месяц: конкретный план**

Я бы не пытался пройти все 8 проектов за месяц. Лучше сделать первые три качественно.

## **План на 4 недели**

**Неделя 1 — знакомство с CUDA**

Фундамент

- Проверить GPU и установить CUDA Toolkit.
- Собрать простую программу через nvcc.
- Написать CPU Vector Add.
- Написать CUDA Vector Add.
- Проверить результаты.
- Замерить время.

**Неделя 2 — работа с памятью**

- Изучить global/shared memory.
- Написать memory benchmark.
- Проверить coalesced и strided access.
- Сравнить разные размеры блоков.
- Составить таблицу результатов.

**Неделя 3 — параллельные алгоритмы**

- Реализовать Reduction.
- Реализовать shared memory reduction.
- Добавить warp shuffle.
- Сравнить CPU и GPU.
- Проверить ошибки через Compute Sanitizer.

**Неделя 4 — первая оптимизация**

- Реализовать несколько вариантов Vector Add.
- Изучить Nsight Compute.
- Найти bottleneck.
- Оптимизировать один kernel.
- Оформить результаты в README.

# **6. Как понять, что ты действительно освоил тему**

Очень рекомендую правило: не переходить к следующему проекту, пока не можешь ответить на следующие вопросы.

После Vector Add:

- Что такое kernel?
- Чем host отличается от device?
- Что такое grid и block?
- Почему kernel запускается асинхронно?
- Почему GPU может проигрывать CPU на маленьких массивах?

После Memory Explorer:

- Чем global memory отличается от shared memory?
- Что такое coalescing?
- Что такое warp?
- Почему strided access может быть медленным?

После Reduction:

- Почему нужна синхронизация?
- Что такое race condition?
- Как работает warp shuffle?
- Почему нельзя просто суммировать значения всех потоков без синхронизации?

После GEMM:

- Что такое tiling?
- Почему shared memory помогает?
- Что такое arithmetic intensity?
- Почему GEMM обычно эффективнее GEMV при увеличении batch size?
