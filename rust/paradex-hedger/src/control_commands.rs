//! Parses dashboard commands from a fixed set of whole phrases.

/// Phrases the dashboard can display in command help.
pub(crate) const SUPPORTED_PHRASES: &[&str] = &[
    "help",
    "status",
    "show portfolio",
    "show positions",
    "show greeks",
    "show trades",
    "show hedge",
    "show pnl",
    "cover 0.01 btc",
    "cover .01 btc",
    "buy back 0.01 btc",
    "buy back .01 btc",
];

/// A dashboard request with fixed scope and no user-supplied order parameters.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum ControlCommand {
    Help,
    Status,
    Portfolio,
    Greeks,
    Trades,
    Hedge,
    Cover,
}

impl ControlCommand {
    /// Matches an entire single-line phrase, ignoring case, spaces, and tabs between words.
    pub(crate) fn parse(input: &str) -> Result<Self, &'static str> {
        if input.len() > 256 {
            return Err("Use one command of at most 256 bytes. Type help for examples.");
        }
        if input
            .bytes()
            .any(|byte| !byte.is_ascii_graphic() && !matches!(byte, b' ' | b'\t'))
        {
            return Err("Enter one command on a single line. Type help for examples.");
        }

        let phrase = input
            .split_ascii_whitespace()
            .collect::<Vec<_>>()
            .join(" ")
            .to_ascii_lowercase();
        match phrase.as_str() {
            "help" => Ok(Self::Help),
            "status" => Ok(Self::Status),
            "show portfolio" | "show positions" => Ok(Self::Portfolio),
            "show greeks" => Ok(Self::Greeks),
            "show trades" => Ok(Self::Trades),
            "show hedge" | "show pnl" => Ok(Self::Hedge),
            "cover 0.01 btc" | "cover .01 btc" | "buy back 0.01 btc" | "buy back .01 btc" => {
                Ok(Self::Cover)
            }
            "" => Err("Enter a command such as status or show portfolio."),
            _ => Err("Unknown command. Try show portfolio, cover 0.01 BTC, or help."),
        }
    }

    /// Display name for the recognized action.
    pub(crate) fn label(self) -> &'static str {
        match self {
            Self::Help => "Command help",
            Self::Status => "Connection status",
            Self::Portfolio => "Portfolio positions",
            Self::Greeks => "Portfolio Greeks",
            Self::Trades => "Recent activity",
            Self::Hedge => "Current hedge and P&L",
            Self::Cover => "Cover 0.01 BTC on Thalex testnet",
        }
    }

    /// DOM element the dashboard can focus for a read command.
    pub(crate) fn section(self) -> Option<&'static str> {
        match self {
            Self::Status => Some("account-feed"),
            Self::Portfolio => Some("positions-title"),
            Self::Greeks => Some("greeks-title"),
            Self::Trades => Some("activity-title"),
            Self::Hedge => Some("hedge-title"),
            Self::Help | Self::Cover => None,
        }
    }

    /// Indicates that submitting this command requests the fixed testnet order.
    pub(crate) fn is_order(self) -> bool {
        matches!(self, Self::Cover)
    }
}

#[cfg(test)]
mod tests {
    use super::{ControlCommand, SUPPORTED_PHRASES};

    #[test]
    fn parses_phrases_listed_in_help() {
        assert!(
            SUPPORTED_PHRASES
                .iter()
                .all(|phrase| ControlCommand::parse(phrase).is_ok())
        );
    }

    #[test]
    fn normalizes_uppercase_and_horizontal_spacing() {
        assert_eq!(
            ControlCommand::parse("\tBUY   BACK \t  .01 BTc  "),
            Ok(ControlCommand::Cover)
        );
        assert_eq!(
            ControlCommand::parse("  SHOW\tPOSITIONS"),
            Ok(ControlCommand::Portfolio)
        );
    }

    #[test]
    fn only_accepts_the_fixed_cover_order() {
        let order_phrases: Vec<_> = SUPPORTED_PHRASES
            .iter()
            .copied()
            .filter(|phrase| ControlCommand::parse(phrase).is_ok_and(ControlCommand::is_order))
            .collect();
        assert_eq!(
            order_phrases,
            [
                "cover 0.01 btc",
                "cover .01 btc",
                "buy back 0.01 btc",
                "buy back .01 btc"
            ]
        );
    }

    #[test]
    fn rejects_commands_outside_the_fixed_scope() {
        for input in [
            "take profit",
            "close all",
            "cover my short",
            "don't cover 0.01 btc",
            "cover 0.01 btc if profitable",
            "cover 0.01 btc then show pnl",
            "cover 0.01 btc\nshow pnl",
            "cover 0.01 btc\r",
            "cover 0.01 btc\0",
            "cover 0.01\u{00a0}btc",
            "cover 0.01 btc; echo done",
            "cover 0.01 btc $(whoami)",
            "cover 0.02 btc",
            "cover 0.015 btc",
            "cover 0.010 btc",
            "cover 0.01 eth",
            "cover 0.01 btc on mainnet",
            "cover 0.01 btc on paradex",
        ] {
            assert!(ControlCommand::parse(input).is_err(), "accepted {input:?}");
        }
    }

    #[test]
    fn enforces_input_length_limit_before_normalization() {
        let limit = format!("{}status", " ".repeat(250));
        assert_eq!(ControlCommand::parse(&limit), Ok(ControlCommand::Status));
        assert!(ControlCommand::parse(&format!("{limit} ")).is_err());
    }
}
