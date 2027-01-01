# video 840：Capability Feasibility 判断审查（冻结版）

**审查对象：** `outputs/mvp_r1_840_qa_r1/videos/840/feasibility.json`

**调用信息：** 1 次调用，22.7 s，输入 2,955 / 输出 867 / 思考 4,427 token。

**输入：** 只有解析结果 `events.json`（缓存复用，与 parser review 审查的是同一份），不含视频。

**规则闸门：** 所有输出都经过了 `assess_feasibility` 的代码规则闸门，没有任何一项被闸门降级，所以下表中 `model_status` 与最终 `status` 完全相同。

## 逐项判断

| 能力 | 模型判断 | 引用的事件 | 我的判断 | 依据 |
|---|---|---|---|---|
| **Event Sequence** | supported | E3, E4, E5, E7 | **supported，结论正确** | E3、E4、E5 都已人工核验，时间准确，按顺序排列。被引用的 E7 时间有误（见 parser review），但即使去掉它，剩下 3 个事件也够。顺带一提，模型没有引用 E1（男性走向操作台），而它恰好是唯一的跨人物事件，后来 Q1 用到了它。 |
| **Object State Tracking** | supported | E5, E7 | **supported，结论正确，但所引证据有一半是错的** | 冰箱"关→开→关"确实都发生了：18.0–18.5 s 打开，25.5–25.6 s 关上。但 E7 给出的关门时间是错的，而这个错误时间被原样传到了生成器。啤酒的位置变化（E2、E6）没有被引用，这是对的。 |
| **Information Visibility** | **supported** | E1, E2 | **应为 uncertain** | 1. 不同房间不等于看不见。客厅和厨房之间是门洞，有没有视线遮挡，画面上无法判断。<br>2. 这项能力要求"另一个人看不到某件事"，而这件事本身（E2 拿起啤酒）没有被证实：只看到弯腰，物体是 `annotation_only`。<br>3. 女性在客厅的镜头只有约 1.5 s（6.75–8.25 s）。 |
| **Belief Tracking** | unsupported | — | **unsupported，正确** | 没有"一个人不在场时物体被移动，而他之后需要这个物体"的结构 |
| **Social Goal** | unsupported | — | **unsupported，正确** | 两人之间没有互动 |

## 规则闸门的漏洞

1. **Information Visibility 被误判为 supported，闸门没有拦下来。**
   - 原因一：闸门只检查被引用的事件是否满足"可用事件"条件，即 confidence 为 high/medium、source 为 observed/both、actor 已知。E2 的 source 是 `both`，所以算可用。但它的 object 是 `annotation_only`。
   - 原因二：prompt 本身就有问题。它举的例子是"P2 is shown in a different room while P1 acts"（P2 在另一个房间时 P1 在做事），而模型照着这个例子推理了。
   - **这次没有造成影响**，因为本轮的目标能力只有 Event Sequence 和 Object State Tracking，Information Visibility 不会进入生成。但如果下一轮把它加进目标能力，这条漏洞就会产生错误题目。
2. **supported 的判断引用了时间错误的事件（E7）。** 闸门无法发现这个问题，因为它不看视频。发现这个问题的是下游 C3 审计（逐条核对 CoT 中的 claim）。
3. **Belief Tracking 依赖 Information Visibility 的规则这次没有触发**，因为模型自己就给了 unsupported。这条规则的逻辑是对的。

## 建议（尚未实施，需你批准）

- **修改 prompt：** Information Visibility 的条件改为三项同时满足：
  1. 那件"看不到的事"本身是看见了的，即 source 为 observed 或 both，且 object_source 不是 `annotation_only`；
  2. 有画面证据表明另一个人在这段时间不在场，或者视线被挡住；
  3. 持续时间不少于 2 s。

  同时删掉"different room while P1 acts"这个例子。
- **修改代码闸门：** 对 information_visibility 和 belief_tracking，如果被引用的事件中有任何 `object_source=annotation_only`，就降为 uncertain。

## 冻结结论

- 本轮的两项目标能力，结论都是 **supported，判断正确**。但 Object State Tracking 所依赖的关门时间是错的。
- 不在本轮目标内的 Information Visibility，模型**判断过宽**，应为 uncertain。
- 模型没有为了凑出可出题的能力而硬判 supported：Belief Tracking 和 Social Goal 都正确给出 unsupported。
