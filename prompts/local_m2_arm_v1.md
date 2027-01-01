Task for this scene (Local, mechanism-guided generation):
A diagnosis of a student model's errors found this failure mechanism (Teacher hypothesis, not a fact):
M2 "sincere-looking surface over hostile or mocking intent". The student takes a literally positive, agreeing, grateful, sympathetic or playful-looking line or display at face value, and misses the prosody, facial expression, context or other people's reactions showing that the speaker actually means annoyance, mockery, contempt or criticism.

Each slot is one OPTIONAL question. Fill a slot only if the scene really contains a separate instance of this structure:
- a speaker whose literal words or visible display, read at face value, suggest a sincere positive attitude; and
- decisive evidence in the clips (tone of voice, face, timing, another person's reaction, what happens next) that the intended attitude or goal is different.
Ask what that speaker actually feels, means or wants at that moment. Include a surface_reading distractor (the face-value reading) and set target_category to the slot's category.

Do not pad. Each question must test a different speaker, a different moment or a different mental state (attitude vs goal vs belief about the other person). Two questions about the same line with reworded options count as duplicates: write one and skip the other. If the sarcasm is spelled out in the words of a line, say so honestly with modality_requirement text_sufficient. If no instance meets the rules, skip every slot with the reason. Zero questions is an acceptable result.

{slots}
