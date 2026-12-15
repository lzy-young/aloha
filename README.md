<p align="center"><img src="assets/branding/hero_banner.png" width="90%" alt="Aloha"></p>

<h1 align="center">基于人类演示的 Aloha GUI Agent</h1>
<p align="center">让智能体从人的操作示范中学习，并将经验迁移到新的软件任务。</p>
<p align="center"><img src="https://img.shields.io/badge/Platforms-Windows_|_macOS-purple" alt="Platforms"> <img src="https://img.shields.io/badge/License-Apache--2.0-lightgrey" alt="License"></p>

## 项目简介

本项目研究一种由人类演示驱动的 GUI 自动化框架，目标是利用真实操作经验提升 GUI Agent 在不同软件和任务间的泛化能力，并进一步探索将这一范式迁移到 GUI 自动化测试。

Aloha 将人类演示解析为可复用的操作技能和参考轨迹，存入向量经验库；执行新任务时，先通过检索增强生成（RAG）召回相关经验，再由多智能体框架规划并执行桌面操作。项目也接入 OSWorld 环境进行在线任务测试。

## 我的工作

我围绕人类演示经验驱动的 GUI Agent 完成了以下工作：

- 阅读 GUI Agent、人类演示学习与 GUI 自动化测试相关研究，搭建多智能体协作框架。
- 构建人类演示经验向量知识库，解析演示视频并将内容转化为软件操作技能和参考轨迹，沉淀到经验库中。
- 将 RAG 接入任务执行流程，在生成操作方案前召回相关演示经验，供智能体参考。
- 将框架接入 OSWorld 测试环境，开展在线任务测试并记录评测结果。
- 尝试将演示驱动的经验复用范式迁移到 GUI 自动化测试场景。

## 阶段成果

产出一套基于人类演示的 GUI Agent 框架。在 OSWorld 测试中，基于 UI-TARS-1.5-7B 的实验准确率达到 **50%**，高于基座水平 **27%**。该结果对应当前实验配置，具体表现会受到模型、任务集和运行环境影响。

## 工作流程

1. **采集演示**：录制人类完成桌面软件任务的过程。
2. **解析经验**：从演示视频与操作记录中提取可复用技能和参考轨迹。
3. **存入经验库**：将结构化经验写入向量知识库。
4. **检索后生成**：接到新任务时先用 RAG 召回相关经验，再由多智能体规划操作。
5. **执行与评测**：在目标桌面软件中执行任务，并可接入 OSWorld 进行在线测试。

## 演示示例

| 示例 | 操作演示 |
| --- | --- |
| 机票预订 | ![机票预订](assets/demos/air.gif) |
| Excel 矩阵转置 | ![Excel 矩阵转置](assets/demos/excel.gif) |
| PowerPoint 修改背景 | ![PowerPoint 修改背景](assets/demos/ppt.gif) |
| Git 操作 | ![Git 操作](assets/demos/git.gif) |

## 环境与安装

### 环境要求

- Windows 10 及以上版本或 macOS
- Python 3.10 及以上版本
- 按实验配置准备可用的视觉语言模型及其本地凭据
- 用于录制人类演示的 Aloha Recorder

### 安装

~~~bash
git clone https://github.com/lzy-young/aloha.git
cd aloha
python -m venv .venv
~~~

激活虚拟环境并安装依赖：

~~~bash
# Windows
.venv\Scripts\activate

# macOS
source .venv/bin/activate

pip install -r requirements.txt
~~~

请根据本机环境配置模型与桌面执行参数。真实 API Key 等凭据应保存在本地配置中，不要提交到仓库。Recorder 可从仓库 Releases 页面获取；录制项目可放在 Aloha_Learn/projects/。

## 运行示例

1. 录制工作流，并将项目保存到 Aloha_Learn/projects/<project_name>/。
2. 将录制内容解析为轨迹：

~~~bash
python Aloha_Learn/parser.py <project_name>
~~~

3. 准备或引用生成的轨迹，运行 Aloha：

~~~bash
python Aloha_Act/scripts/aloha_run.py --task "你的任务描述" --trace_id "<trace_id>"
~~~

模型、桌面环境和任务参数由 Aloha_Act/ 下的配置控制。

## 项目结构

- Aloha_Learn/：演示项目、视频与操作解析、技能及轨迹学习。
- Aloha_Act/：任务规划、智能体操作、桌面执行及模型配置。
- assets/：项目图示、评测图表和演示素材。
- demo_videos/：执行过程演示。

## 致谢与引用

本仓库记录我在 Aloha 演示解析、经验检索、多智能体执行与评测接入方面的实现工作。ShowUI-Aloha 的研究及上游组件归其原作者所有。引用相关研究时请使用原论文信息：

~~~bibtex
@article{showui_aloha,
  title   = {ShowUI-Aloha: Human-Taught GUI Agent},
  author  = {Zhang, Yichun and Guo, Xiangwu and Goh, Yauhong and Hu, Jessica and Chen, Zhiheng and Wang, Xin and Gao, Difei and Shou, Mike Zheng},
  journal = {arXiv:2601.07181},
  year    = {2026}
}
~~~

## 许可证

本项目采用 Apache-2.0 许可证，详见 LICENSE。
