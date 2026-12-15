<p align="center"><img src="assets/branding/hero_banner.png" width="90%" alt="ShowUI-Aloha"></p>
<h1 align="center">ShowUI-Aloha — Human-Taught Computer-Use Agent</h1>
<p align="center">Teach a desktop workflow once; Aloha turns the demonstration into a reusable task procedure.</p>
<p align="center"><img src="https://img.shields.io/badge/Platforms-Windows_|_macOS-purple" alt="Platforms"> <img src="https://img.shields.io/badge/License-Apache--2.0-lightgrey" alt="License"></p>

## About this project

ShowUI-Aloha is a computer-use agent for desktop workflows. It captures a human demonstration, converts it into a structured trace, plans how to apply that workflow to a new request, and executes mouse and keyboard actions on the desktop.

The pipeline is **Recorder → Learner → Planner → Actor → Executor**.

## My work

I develop and maintain this Aloha implementation. My work in this repository includes:

- Building the demonstration-to-execution workflow across <code>Aloha_Learn</code> and <code>Aloha_Act</code>, including parsing recorded projects into traces and running those traces through the agent.
- Organizing the agent into separate learning, planning, acting, and execution components so each stage can be extended independently.
- Integrating desktop interaction for Windows and macOS, including mouse, keyboard, typing, scrolling, and hotkey actions.
- Connecting Aloha to OSWorld-style task evaluation and maintaining benchmark scripts, examples, and result visualizations in this repository.
- Preparing end-to-end examples and documentation for recording a workflow, converting it to a trace, and executing a new task with that trace.

### Evaluation snapshot

The results currently reported with this project are **217 successful tasks out of 361 OSWorld-style tasks** under a strict binary metric. This is the result snapshot recorded by this repository; results depend on the configured models, environment, and evaluation setup.

## How the pipeline works

1. **Record** a human workflow with the Aloha Recorder. The demonstration contains screen and input events.
2. **Learn** a reusable action trace from the recorded project.
3. **Plan** how the learned procedure applies to the requested task.
4. **Act and execute** the planned mouse and keyboard actions in the target desktop application.

## Demo gallery

| Example | Workflow |
| --- | --- |
| Air-ticket booking | ![Air-ticket booking](assets/demos/air.gif) |
| Excel matrix transpose | ![Excel matrix transpose](assets/demos/excel.gif) |
| PowerPoint background editing | ![PowerPoint background editing](assets/demos/ppt.gif) |

![Editing a GitHub repository](assets/demos/git.gif)

## Setup

### Requirements

- Windows 10+ or macOS
- Python 3.10+
- An API key for a supported vision-language model
- The Aloha Recorder for capturing demonstrations

### Install

<pre><code>git clone https://github.com/lzy-young/aloha.git
cd aloha
python -m venv .venv
</code></pre>

Activate the environment and install dependencies:

<pre><code># Windows
.venv\Scripts\activate

# macOS
source .venv/bin/activate

pip install -r requirements.txt
</code></pre>

Configure model credentials using the example configuration in <code>Aloha_Act/config/</code>. Keep real API keys local and out of version control.

Download the Recorder for your platform from the repository's Releases page. A recommended place for recorded projects is <code>Aloha_Learn/projects/</code>.

## Run an end-to-end task

1. Record a workflow and save the project under <code>Aloha_Learn/projects/&lt;project_name&gt;/</code>.
2. Parse the recording into a trace:

<pre><code>python Aloha_Learn/parser.py &lt;project_name&gt;
</code></pre>

3. Place or reference the generated trace, then run Aloha:

<pre><code>python Aloha_Act/scripts/aloha_run.py --task "Your task" --trace_id "&lt;trace_id&gt;"
</code></pre>

The exact model and desktop settings are controlled by configuration files under <code>Aloha_Act/</code>.

## Repository map

- <code>Aloha_Learn/</code> — demonstration projects, parsing, and learned traces.
- <code>Aloha_Act/</code> — task planning, agent actions, desktop execution, and model configuration.
- <code>assets/</code> — diagrams, benchmark charts, and demo media.
- <code>demo_videos/</code> — execution demonstrations.

## Attribution

This repository contains my implementation and engineering work on Aloha. The ShowUI-Aloha research and upstream components are credited to their original authors below.

If you use the ShowUI-Aloha research, please cite:

<pre><code>@article{showui_aloha,
  title   = {ShowUI-Aloha: Human-Taught GUI Agent},
  author  = {Zhang, Yichun and Guo, Xiangwu and Goh, Yauhong and Hu, Jessica and Chen, Zhiheng and Wang, Xin and Gao, Difei and Shou, Mike Zheng},
  journal = {arXiv:2601.07181},
  year    = {2026}
}
</code></pre>

## License

Apache-2.0. See [LICENSE](LICENSE).
