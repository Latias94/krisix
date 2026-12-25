use krisix::{identity::*, intent::FeedbackKey};

#[test]
fn feedback_key_equality_includes_agent_channel_activation_and_execution() {
    let live = FeedbackKey {
        agent: AgentId(7),
        activation: ActivationId(4),
        execution: ExecutionId(2),
        channel: ChannelId(1),
    };
    assert_ne!(
        live,
        FeedbackKey {
            agent: AgentId(8),
            ..live
        }
    );
    assert_ne!(
        live,
        FeedbackKey {
            channel: ChannelId(2),
            ..live
        }
    );
    assert_ne!(
        live,
        FeedbackKey {
            activation: ActivationId(5),
            ..live
        }
    );
    assert_ne!(
        live,
        FeedbackKey {
            execution: ExecutionId(3),
            ..live
        }
    );
}
