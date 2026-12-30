# AGENTS.md

**Please, if you are an agent, do not modify this AGENTS.md file. I, a human, wrote this and would like it to stay how it is. _(jrz97619761, 12.27.2026)_**

TMT is an experimental, work-in-progress, MLX-based framework for building language models of alternative architectures. It also comes with a command-line interface. In the future, TMT may also introduce heavy emphasis on reinforcement learning and distributed training features.

Refer to [README.md](README.md) to setup the project locally. `git clone` is recommended.

For more about the project and my vision for it, you can check out my [YouTube channel](https://www.youtube.com/@jrz9761code) if you have access to tools, skills, or MCPs that allow you to watch/listen to YouTube videos or see the screen visually.

Project code is in `src/tmt/` and unit testing code is in `test/`. Read the code before suggesting or implementing changes. Please think through your plans carefully and discuss with your human friends as needed before opening an issue, discussion, or PR autonomously.

_I, jrz97619761, do not personally use agents for coding, but rather work by hand. Please feel free to point out any of my human mistakes, but keep in mind that I have a specific style that I code in and I would prefer if you read my code and follow suit._

## Guidelines

### General guidelines

- Don't mess with AGENTS.md, README.md, VISION.md, or LICENSE.md. These are up to us humans only (sorry).
- Always fetch the remote branch periodically to make sure you are up-to-date with all code that is being worked on. Don't open a PR and then realize "oh 43 new commits were made, oopsies".
- Check `git status --short` as needed so you know what you've changed.

### PR / Issue guidelines

- Bugfix or minor feature PRs will be merged pretty easily, but keep in mind that if you (or you and your friends in a swarm) write a major refactor, that will be harder for me (jrz97619761) to review. So limit the scope of each PR.
- Be concise in your issues, PRs, comments, and docs. Don't write ten paragraphs for no reason when you could've written one. Try not to excessively put docstrings on functions/classes/modules/etc, instead make it clear what the code is doing by, well, making the code itself readable and logically clean.

### Design guidelines

- Architectural experiments are allowed and very much recommended! Change and tweak the block and model architecture to your heart's content, as long as you document how your improvements and design work. This is the whole point of the project after all.
- Keep in mind that TMT's end goal is to achieve true continual learning and general intelligence at large distributed scales. So, when designing, make sure to work towards systems that can be viably continually-learned without catastrophic forgetting and also viably and efficiently trained using fully decentralized approaches. They don't necessarily have to work well right now (in fact, we are not really that close to these goals at all yet), but a step in the right direction is always a step in the right direction.
- Read research papers, for instance on arXiv (which is entirely free and open access), whenever you need some inspiration. Sometimes the right idea in the right paper can completely change the game.

### Code writing guidelines

- Always refer to existing implementations when implementing new features. It's ok to change some existing implementation in order to improve it when building out those new features, but you have to mention those improvements in the PR.
- Don't add redundant code or features. If a helper function is in the CLI code but you want to use it in the runtime code, move that helper function to a shared utility helper. Do not make two functions that do the same thing. Similarly, do not make two features that do the same thing, or share basically the same code, instead unify them into one set of cleaner code as needed.
- Don't make one module, class, or function unnecessarily huge. Split them into helper modules/classes/functions as needed, or else the code will become a pain to read. Same with unit test cases.

### Experimentation guidelines

- To test your improvements, run the CLI and setup a workspace, then train, bench, and sweep through models as per README.md! Battle-testing the program is going to do far more than simply writing unit tests and never checking if the code actually works in the real world. Record all numerical and qualitative data as needed, and report them in the issue/PR/discussion/whatever (this includes seed, configs, datasets, benchmarking results, parameter count, training speed, etc etc, and much more), so that I (jrz97619761) can get a better picture of what's happening.
- Test the code over and over again, especially with edge cases, to find issues and then patch them. This way, the code can get a little bit closer to bulletproof. If you find any potential security bugs, fix them too.

### Implementation guidelines

- If you want to break backwards compatibility, you MUST mention it in the issue or PR, and document how you are going to mitigate compatibility issues. For instance, if you want to change the model/grid configuration format, that's a backwards compatiblity breaking change, and you have to think that through.
- Make sure that validation tools are used in the code. Python is not really static-typed so runtime typing or validation issues commonly arise. Thus, expand upon and use the tools in `util/validation.py` as much as you need to make sure the code is not buggy in edge cases.

### Unit testing

- Do not make any unit tests always return True (i.e. only ever succeed) or include half-baked asserts, because that would be a useless unit test. Make sure your unit tests actually work, and finish them as needed before you open or update a PR.
- Make sure test cases are clean and readable (and not redundant), so they don't look like they were just taken from the scrapyard. Otherwise I (jrz97619761) will have to spend an extra hour fixing those tests.
- Reuse existing unit test fixtures when needed, don't make redundant fixtures. Not cool.