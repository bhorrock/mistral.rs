use mistralrs::tool;

#[tool(description = "Drive the robot")]
#[allow(dead_code)]
fn drive(
    zone: String,
    distance: f64,
    angle: f64,
    route: Option<String>,
    mode: Option<String>,
    boost: Option<bool>,
) -> anyhow::Result<String> {
    Ok(format!(
        "{zone} {distance} {angle} {route:?} {mode:?} {boost:?}"
    ))
}

#[test]
fn schema_keeps_declared_argument_order() {
    let parameters = drive_tool().function.parameters.unwrap();
    let names = parameters["properties"]
        .as_object()
        .unwrap()
        .keys()
        .map(String::as_str)
        .collect::<Vec<_>>();
    assert_eq!(
        names,
        ["zone", "distance", "angle", "route", "mode", "boost"]
    );
}
